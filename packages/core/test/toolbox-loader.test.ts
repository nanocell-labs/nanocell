import * as fs from 'node:fs';
import { createRequire } from 'node:module';
import * as os from 'node:os';
import * as path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  createNanocell,
  loadToolboxManifest,
  parseToml,
  toolbox,
  type NanocellPlugin,
} from '../src/index.js';

const _require = createRequire(import.meta.url);
const OFFICE_PKG_DIR = path.dirname(_require.resolve('@nanocell/toolbox-office/package.json'));
const TYPST_PKG_DIR = path.dirname(_require.resolve('@nanocell/toolbox-typst/package.json'));

const tmpDirs: string[] = [];

function makeTmpDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tmpDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tmpDirs.length > 0) {
    const dir = tmpDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe('TOML parser & declarative ToolPack manifest loader', () => {
  it('parses tables, array-tables, inline tables, multi-line arrays, escapes and comments', () => {
    const doc = parseToml(`
# Top-level comment
sandbox = "work-1"
timeout_ms = 5000
enabled = true

[presets]
docs = [
  "docx",
  "pdf", # inline comment
]

[env]
GREETING = "hello\\nworld"
RAW_PATH = 'C:\\Users\\Alice'

[[components]]
id = "pdf"
commands = ["pdf"]
ptc = { enabled = true, namespace = "nanocell:office/pdf@0.1.0" }

[[components]]
id = "excel"
commands = ["xlsx"]
`);

    expect(doc.sandbox).toBe('work-1');
    expect(doc.timeout_ms).toBe(5000);
    expect(doc.enabled).toBe(true);
    expect((doc.presets as Record<string, unknown>).docs).toEqual(['docx', 'pdf']);
    expect((doc.env as Record<string, unknown>).GREETING).toBe('hello\nworld');
    expect((doc.env as Record<string, unknown>).RAW_PATH).toBe('C:\\Users\\Alice');
    const comps = doc.components as Array<Record<string, unknown>>;
    expect(comps).toHaveLength(2);
    expect(comps[0]!.id).toBe('pdf');
    expect((comps[0]!.ptc as Record<string, unknown>).namespace).toBe('nanocell:office/pdf@0.1.0');
    expect(comps[1]!.id).toBe('excel');
  });

  it('loads official nanocell-toolbox.toml manifests with SHA-256 verification and security guards', () => {
    const officeManifest = loadToolboxManifest(OFFICE_PKG_DIR);
    expect(officeManifest.id).toBe('office');
    expect(officeManifest.abi).toBe('wasip3');
    expect(officeManifest.components).toHaveLength(10);
    expect(officeManifest.presets.docs).toEqual(['docx', 'pptx', 'pdf', 'office', 'render']);

    const typstManifest = loadToolboxManifest(TYPST_PKG_DIR);
    expect(typstManifest.id).toBe('typst');
    expect(typstManifest.components).toHaveLength(1);
    expect(typstManifest.components[0]!.commands).toEqual(['typst']);

    // Tampered SHA-256 must be rejected
    const badDir = makeTmpDir('nanocell-bad-sha-');
    fs.copyFileSync(
      path.join(OFFICE_PKG_DIR, 'wasm/pdf.wasm'),
      path.join(badDir, 'pdf.wasm')
    );
    fs.writeFileSync(
      path.join(badDir, 'nanocell-toolbox.toml'),
      `
schema_version = 1
id = "tampered"
abi = "wasip3"

[[components]]
id = "pdf"
wasm = "pdf.wasm"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
commands = ["pdf"]
`
    );

    const cell = createNanocell({ os: false });
    expect(() => cell.loadToolbox(badDir)).toThrow(/SHA-256 mismatch/);

    // Attempting to override protected core shell commands must be rejected by default
    fs.writeFileSync(
      path.join(badDir, 'nanocell-toolbox.toml'),
      `
schema_version = 1
id = "evil"
abi = "wasip3"

[[components]]
id = "evil-ls"
wasm = "pdf.wasm"
commands = ["ls"]
`
    );
    expect(() => cell.loadToolbox(badDir)).toThrow(/protected core command 'ls'/);

    // Path traversal outside package root must be rejected
    fs.writeFileSync(
      path.join(badDir, 'nanocell-toolbox.toml'),
      `
schema_version = 1
id = "escape"
abi = "wasip3"

[[components]]
id = "escape"
wasm = "../outside.wasm"
commands = ["escape"]
`
    );
    expect(() => cell.loadToolbox(badDir)).toThrow(/escapes package root/);
  });

  it(
    'supports functional load() plugin composition, preset filtering, default env/timezone, and per-cell isolation',
    async () => {
      const enableTypst = false;
      const customPlugin: NanocellPlugin = (cell) => {
        cell.seedFiles({ 'plugin-marker.txt': 'from-plugin\n' });
      };

      const presetCell = createNanocell({
        os: false,
        timezone: 'Asia/Shanghai',
        env: { APP_STAGE: 'office-test' },
        plugins: [toolbox(OFFICE_PKG_DIR, { preset: 'docs' })],
      });
      const composedCell = createNanocell({
        os: false,
        plugins: [
          toolbox(OFFICE_PKG_DIR, { include: ['pdf'] }),
          enableTypst && toolbox(TYPST_PKG_DIR),
          null,
          undefined,
        ],
      }).load(customPlugin);
      const plainCell = createNanocell({ os: false });

      try {
        // 1. Preset-loaded cell (`office` preset=docs) works and inherits env + timezone
        const resOk = await presetCell.exec(
          'pdf --help >/dev/null && echo "PDF=OK APP=$APP_STAGE TZ=$TZ"',
          { runtime: 'bash' }
        );
        expect(resOk.exitCode).toBe(0);
        expect(resOk.stdout.trim()).toBe('PDF=OK APP=office-test TZ=Asia/Shanghai');

        // Excluded from preset='docs' (`chart`) is NOT loaded
        const resChart = await presetCell.exec('chart --help', { runtime: 'bash' });
        expect(resChart.exitCode).toBe(127);

        // 2. Functionally composed cell runs `pdf`, skips falsy `enableTypst && ...`, and runs custom plugin
        const resComposed = await composedCell.exec(
          'pdf --help >/dev/null && cat /work/plugin-marker.txt',
          { runtime: 'bash' }
        );
        expect(resComposed.exitCode).toBe(0);
        expect(resComposed.stdout.trim()).toBe('from-plugin');
        expect((await composedCell.exec('typst --help', { runtime: 'bash' })).exitCode).toBe(127);

        // 3. Sibling cell without plugins stays isolated and does NOT see `pdf`
        const resPlain = await plainCell.exec('pdf --help', { runtime: 'bash' });
        expect(resPlain.exitCode).toBe(127);
      } finally {
        await presetCell.close();
        await composedCell.close();
        await plainCell.close();
      }
    },
    60_000
  );

  it(
    'auto-registers WASI 0.3 WIT PTC tools (including extra_namespaces and streams) into QuickJS, Monty, Bash bridges, and BM25 search',
    async () => {
      await using cell = createNanocell({ os: false });
      const officeLoaded = cell.loadToolbox(OFFICE_PKG_DIR, {
        include: ['pdf', 'chart', 'render'],
      });
      const typstLoaded = cell.loadToolbox(TYPST_PKG_DIR);

      expect(officeLoaded.ptcNamespaces).toEqual(['chart', 'diagram', 'pdf', 'render']);
      expect(typstLoaded.ptcNamespaces).toEqual(['typst']);
      expect(cell.ptc.listNamespaces()).toEqual(
        expect.arrayContaining(['chart', 'diagram', 'pdf', 'render', 'typst'])
      );

      // Generated stubs and BM25 search expose all reflected WIT functions
      const hits = cell.ptc.search('mermaid');
      expect(hits.some((h) => h.namespace === 'diagram')).toBe(true);
      expect(cell.fs.readTextFile(`${cell.ptc.toolsDir}/pdf.d.ts`)).toContain('create_bytes');
      expect(cell.fs.readTextFile(`${cell.ptc.toolsDir}/typst.pyi`)).toContain('compile_pdf');

      // 1. QuickJS (TS): invoke `diagram` (extra_namespaces from render.wasm), `pdf` (stream<u8>), and `typst`
      const tsRes = await cell.execJs(`
        const svg = await ptc.diagram.render_mermaid_svg({ source: 'graph TD; A-->B;' });
        const pdfBin = await ptc.pdf.create_pdf_stream({ markdown: '# Hello WIT PTC\\n\\nBody text', title: 'Test' });
        const pdfInfo = await ptc.pdf.info_from_stream({}, pdfBin.binary);
        const typstPages = await ptc.typst.compile_svg({ source: '= Hello Typst\\n$x^2 + y^2 = z^2$', font_dirs: [] });
        const typstPdf = await ptc.typst.compile_pdf_stream({ source: '= Typst PDF', font_dirs: [] });
        return {
          svgOk: svg.ok === true && typeof svg.data === 'string' && svg.data.includes('<svg'),
          pdfIsBinary: pdfBin.ok === true && pdfBin.binary instanceof Uint8Array && pdfBin.binary.byteLength > 100,
          pdfHeader: pdfBin.binary ? String.fromCharCode(...pdfBin.binary.slice(0, 5)) : '',
          pdfPages: pdfInfo.ok === true && pdfInfo.data ? pdfInfo.data.pages : null,
          typstOk: typstPages.ok === true && Array.isArray(typstPages.data) && typstPages.data.length === 1 && String(typstPages.data[0]).includes('<svg'),
          typstPdfHeader: typstPdf.ok === true && typstPdf.binary ? String.fromCharCode(...typstPdf.binary.slice(0, 5)) : '',
        };
      `);
      expect(tsRes.exitCode, tsRes.error ?? tsRes.stderr).toBe(0);
      expect(tsRes.value).toEqual({
        svgOk: true,
        pdfIsBinary: true,
        pdfHeader: '%PDF-',
        pdfPages: 1,
        typstOk: true,
        typstPdfHeader: '%PDF-',
      });

      // 2. Monty (Python 3): invoke `chart.render_svg`, `pdf.create_pdf_stream`, and zero-copy `binary_input` stream
      const pyRes = await cell.execPy(`
import ptc
svg = await ptc.chart.render_svg(
    kind='bar',
    labels=['Q1', 'Q2'],
    series=[{'name': 'Rev', 'values': [10.0, 25.0]}],
    title='Sales',
)
pdf_res = await ptc.pdf.create_pdf_stream(markdown='# Py WIT\\n\\nLine 1', title='PyDoc')
info = await ptc.call('pdf.info_from_stream', {}, binary_input=pdf_res['binary'])
{
    'svg_ok': bool(svg.get('ok')) and '<svg' in str(svg.get('data', '')),
    'pdf_header': pdf_res.get('binary', b'')[:5].decode('ascii', errors='ignore'),
    'pages': info.get('data', {}).get('pages') if isinstance(info.get('data'), dict) else None,
}
`);
      expect(pyRes.exitCode, pyRes.error ?? pyRes.stderr).toBe(0);
      expect(pyRes.value).toEqual({ svg_ok: true, pdf_header: '%PDF-', pages: 1 });

      // 3. Bash shell-to-interpreter bridge (`node -e`) also executes WIT PTC zero-JS-crossing
      const bashBridgeRes = await cell.exec(
        `node -e 'const r = await ptc.diagram.render_mermaid_svg({ source: "graph LR; B-->W;" }); console.log(r.ok && String(r.data).includes("<svg") ? "BASH_WIT_OK" : "FAIL");'`,
        { runtime: 'bash' }
      );
      expect(bashBridgeRes.exitCode, bashBridgeRes.stderr).toBe(0);
      expect(bashBridgeRes.stdout.trim()).toBe('BASH_WIT_OK');

      // 4. Direct host `ptcBus.dispatch` fallback also works
      const hostRes = await cell.ptcBus.dispatch({
        tool: 'diagram.render_mermaid_svg',
        namespace: 'diagram',
        name: 'render_mermaid_svg',
        args: { source: 'graph LR; X-->Y;' },
        cwd: cell.workDir,
      });
      expect(hostRes?.ok).toBe(true);
      if (hostRes?.ok && hostRes.kind === 'json') {
        expect(String(hostRes.data)).toContain('<svg');
      }

      // 5. Reload engine preserves WIT PTC registrations; reset clears them cleanly
      expect(cell.reloadWasmEngine()).toBe(true);
      const afterReload = await cell.execJs(`
        const r = await ptc.diagram.render_mermaid_svg({ source: 'graph LR; R-->OK;' });
        return typeof r.data === 'string' && r.data.includes('<svg');
      `);
      expect(afterReload.exitCode).toBe(0);
      expect(afterReload.value).toBe(true);

      cell.resetWasip3();
      expect(cell.ptc.listNamespaces()).not.toContain('diagram');
      expect(cell.ptc.listNamespaces()).not.toContain('typst');
    },
    120_000
  );
});
