use std::borrow::Cow;

use ruff_python_ast::{
    Expr, ModModule, Stmt,
    token::TokenKind,
    visitor::source_order::{SourceOrderVisitor, walk_body, walk_expr, walk_stmt},
};
use ruff_python_parser::{Parsed, parse_module};
use ruff_text_size::Ranged;

/// Check whether `module` already defines or imports `name` at top level.
fn module_binds_top_level_name(module: &ModModule, name: &str) -> bool {
    module.body.iter().any(|stmt| match stmt {
        Stmt::ClassDef(c) => c.name.as_str() == name,
        Stmt::FunctionDef(f) => f.name.as_str() == name,
        Stmt::Import(imp) => imp
            .names
            .iter()
            .any(|a| a.asname.as_ref().unwrap_or(&a.name).as_str() == name),
        Stmt::ImportFrom(imp) => imp
            .names
            .iter()
            .any(|a| a.asname.as_ref().unwrap_or(&a.name).as_str() == name),
        _ => false,
    })
}

/// Check whether `module` contains any load reference to identifier `name`.
fn module_loads_name(module: &ModModule, name: &str) -> bool {
    struct NameLoadFinder<'a> {
        target: &'a str,
        found: bool,
    }

    impl<'a> SourceOrderVisitor<'a> for NameLoadFinder<'_> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if self.found {
                return;
            }
            if let Expr::Name(ident) = expr
                && ident.id.as_str() == self.target
                && ident.ctx.is_load()
            {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut finder = NameLoadFinder {
        target: name,
        found: false,
    };
    walk_body(&mut finder, &module.body);
    finder.found
}

/// Check whether `module` imports a given top-level module name (e.g. `"enum"`, `"http"`).
fn module_imports_module(module: &ModModule, target: &str) -> bool {
    struct ImportFinder<'a> {
        target: &'a str,
        found: bool,
    }

    impl<'a> SourceOrderVisitor<'a> for ImportFinder<'_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if self.found {
                return;
            }
            match stmt {
                Stmt::Import(imp) => {
                    for alias in &imp.names {
                        let name = alias.name.as_str();
                        if name == self.target
                            || name
                                .strip_prefix(self.target)
                                .is_some_and(|rest| rest.starts_with('.'))
                        {
                            self.found = true;
                            return;
                        }
                    }
                }
                Stmt::ImportFrom(imp) => {
                    if let Some(m) = imp.module.as_deref()
                        && (m == self.target
                            || m.strip_prefix(self.target)
                                .is_some_and(|rest| rest.starts_with('.')))
                    {
                        self.found = true;
                        return;
                    }
                }
                _ => {}
            }
            walk_stmt(self, stmt);
        }
    }

    let mut finder = ImportFinder {
        target,
        found: false,
    };
    walk_body(&mut finder, &module.body);
    finder.found
}

/// Collect local aliases imported from `datetime` (e.g. `from datetime import datetime as DT`).
fn collect_datetime_aliases(module: &ModModule) -> (Vec<String>, Vec<String>) {
    let mut dt_names = vec!["datetime".to_string()];
    let mut time_names = vec!["time".to_string()];

    struct DtAliasFinder<'a> {
        dt_names: &'a mut Vec<String>,
        time_names: &'a mut Vec<String>,
    }

    impl<'a> SourceOrderVisitor<'a> for DtAliasFinder<'_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if let Stmt::ImportFrom(imp) = stmt
                && imp.level == 0
                && imp.module.as_deref() == Some("datetime")
            {
                for alias in &imp.names {
                    let local = alias
                        .asname
                        .as_ref()
                        .unwrap_or(&alias.name)
                        .as_str()
                        .to_string();
                    if alias.name.as_str() == "datetime" && !self.dt_names.contains(&local) {
                        self.dt_names.push(local);
                    } else if alias.name.as_str() == "time" && !self.time_names.contains(&local) {
                        self.time_names.push(local);
                    }
                }
            }
            walk_stmt(self, stmt);
        }
    }

    let mut finder = DtAliasFinder {
        dt_names: &mut dt_names,
        time_names: &mut time_names,
    };
    walk_body(&mut finder, &module.body);
    (dt_names, time_names)
}

/// Returns `true` when `expr` is statically guaranteed NOT to be a `ZoneInfo` instance
/// (e.g. `None`, `timezone.utc`, `_dt.timezone.utc`, `timezone(...)`, `_dt.timezone(...)`),
/// allowing the AST rewriter to skip wrapping calls that only pass built-in fixed offsets.
fn is_statically_non_zoneinfo(expr: &Expr) -> bool {
    match expr {
        Expr::NoneLiteral(_) => true,
        // `timezone.utc`, `timezone.min`, `timezone.max`, `_dt.timezone.utc`, etc.
        Expr::Attribute(attr)
            if matches!(attr.attr.as_str(), "utc" | "min" | "max") =>
        {
            match &*attr.value {
                Expr::Name(n) => n.id.as_str() == "timezone",
                Expr::Attribute(inner) => inner.attr.as_str() == "timezone",
                _ => false,
            }
        }
        // `timezone(...)` or `_dt.timezone(...)`
        Expr::Call(call) => match &*call.func {
            Expr::Name(n) => n.id.as_str() == "timezone",
            Expr::Attribute(attr) => attr.attr.as_str() == "timezone",
            _ => false,
        },
        _ => false,
    }
}

/// Find the byte offset right after leading comments/blank lines, an optional module docstring,
/// and any `from __future__ import ...` statements using the parsed Python AST and token stream.
///
/// Returns `(insert_offset, inline_semicolon)`: when `inline_semicolon` is `true`, the first
/// non-prelude statement shares a semicolon-separated line with the prelude (e.g.
/// `from __future__ import annotations; x = bytearray()`), so the caller should inject
/// `from ... import ...; ` inline instead of inserting a newline.
fn find_python_prelude_insert_point(parsed: &Parsed<ModModule>) -> Option<(usize, bool)> {
    let body = &parsed.syntax().body;
    let mut idx = 0;

    // 1. Optional leading module docstring.
    if let Some(Stmt::Expr(expr_stmt)) = body.first()
        && matches!(&*expr_stmt.value, Expr::StringLiteral(_))
    {
        idx = 1;
    }

    // 2. Any `from __future__ import ...` statements immediately following.
    while let Some(Stmt::ImportFrom(import_from)) = body.get(idx) {
        if import_from.level == 0 && import_from.module.as_deref() == Some("__future__") {
            idx += 1;
        } else {
            break;
        }
    }

    // No executable statements after the prelude.
    let first_stmt = body.get(idx)?;

    if idx == 0 {
        // Place right before the first non-trivia token (keeps BOM, shebang, encoding cookie,
        // and handles parenthesized leading expressions like `(bytearray())`).
        let first_tok = parsed.tokens().iter().find(|t| {
            !matches!(
                t.kind(),
                TokenKind::Comment | TokenKind::NonLogicalNewline | TokenKind::Newline
            )
        });
        let offset = first_tok
            .map(|t| t.start().to_usize())
            .unwrap_or_else(|| first_stmt.start().to_usize());
        return Some((offset, false));
    }

    // Advance past the last prelude statement's terminator (`Newline` or `;`) via O(log T) binary search.
    let prev_end = body[idx - 1].end();
    let all_tokens = parsed.tokens();
    let start_idx = all_tokens.partition_point(|t| t.start() < prev_end);
    let mut tokens = all_tokens[start_idx..].iter().peekable();

    while let Some(tok) = tokens.next() {
        match tok.kind() {
            TokenKind::Newline => {
                return Some((tok.end().to_usize(), false));
            }
            TokenKind::Semi => {
                // Skip trailing comments / non-logical newlines after `;`.
                while let Some(next) = tokens.peek() {
                    match next.kind() {
                        TokenKind::Comment | TokenKind::NonLogicalNewline => {
                            tokens.next();
                        }
                        TokenKind::Newline => {
                            if let Some(nl) = tokens.next() {
                                return Some((nl.end().to_usize(), false));
                            }
                        }
                        _ => {
                            return Some((next.start().to_usize(), true));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Some((first_stmt.start().to_usize(), false))
}

struct SourceEdit {
    start: usize,
    end: usize,
    /// Tie-breaker for zero-length insertions at the same byte offset:
    /// higher `priority` is emitted FIRST (so outer wrappers wrap inner ones).
    priority: i64,
    replacement: String,
}

fn collect_assigned_names<'a>(
    target: &'a Expr,
    seen: &mut std::collections::HashSet<&'a str>,
    out: &mut Vec<String>,
) {
    match target {
        Expr::Name(n) => {
            let s = n.id.as_str();
            if !(s.starts_with("__") && s.ends_with("__")) && seen.insert(s) {
                out.push(s.to_string());
            }
        }
        Expr::Tuple(t) => {
            for elt in &t.elts {
                collect_assigned_names(elt, seen, out);
            }
        }
        Expr::List(l) => {
            for elt in &l.elts {
                collect_assigned_names(elt, seen, out);
            }
        }
        _ => {}
    }
}

/// Returns the leading indentation of the line containing `offset` if ONLY whitespace precedes
/// `offset` on that line; returns `None` for inline constructs (e.g. `if c: class X(Enum): ...`).
fn leading_line_indent_at(source: &str, offset: usize) -> Option<&str> {
    let line_start = source[..offset].rfind('\n').map_or(0, |i| i + 1);
    let prefix = &source[line_start..offset];
    if prefix.bytes().all(|b| b == b' ' || b == b'\t') {
        Some(prefix)
    } else {
        None
    }
}

fn collect_enum_class_edits(
    source: &str,
    parsed: &Parsed<ModModule>,
    edits: &mut Vec<SourceEdit>,
) -> bool {
    struct EnumClassCollector<'a> {
        source: &'a str,
        parsed: &'a Parsed<ModModule>,
        edits: &'a mut Vec<SourceEdit>,
        modified: bool,
    }

    impl<'a> SourceOrderVisitor<'a> for EnumClassCollector<'_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if let Stmt::ClassDef(cls) = stmt
                && let Some(arguments) = &cls.arguments
                && !arguments.args.is_empty()
            {
                // Locate the `class` keyword token (after any existing decorators) so
                // `@_nc_enum_class(...)` is inserted as the innermost decorator.
                let search_from = cls
                    .decorator_list
                    .last()
                    .map_or(cls.range.start(), |d| d.range.end());
                let tokens = self.parsed.tokens();
                let start_idx = tokens.partition_point(|t| t.start() < search_from);
                if let Some(class_tok) = tokens[start_idx..]
                    .iter()
                    .find(|t| t.kind() == TokenKind::Class)
                    && let Some(indent) =
                        leading_line_indent_at(self.source, class_tok.start().to_usize())
                {
                    let mut member_names = Vec::new();
                    let mut seen_names = std::collections::HashSet::new();
                    for body_stmt in &cls.body {
                        match body_stmt {
                            Stmt::Assign(a) => {
                                for target in &a.targets {
                                    collect_assigned_names(target, &mut seen_names, &mut member_names);
                                }
                            }
                            Stmt::AnnAssign(a) if a.value.is_some() => {
                                collect_assigned_names(&a.target, &mut seen_names, &mut member_names);
                            }
                            _ => {}
                        }
                    }

                    let class_pos = class_tok.start().to_usize();
                    let tuple_items = member_names
                        .iter()
                        .map(|n| format!("{n:?}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let tuple_lit = if member_names.len() == 1 {
                        format!("({tuple_items},)")
                    } else {
                        format!("({tuple_items})")
                    };
                    self.edits.push(SourceEdit {
                        start: class_pos,
                        end: class_pos,
                        priority: 100,
                        replacement: format!("@_nc_enum_class({tuple_lit})\n{indent}"),
                    });

                    // Unwrap any EnumType base classes (`class Child(MyEnum):`).
                    for base in &arguments.args {
                        if matches!(base, Expr::Starred(_)) {
                            continue;
                        }
                        let b_start = base.start().to_usize();
                        let b_end = base.end().to_usize();
                        self.edits.push(SourceEdit {
                            start: b_start,
                            end: b_start,
                            priority: 50,
                            replacement: "_nc_enum_base(".to_string(),
                        });
                        self.edits.push(SourceEdit {
                            start: b_end,
                            end: b_end,
                            priority: -50,
                            replacement: ")".to_string(),
                        });
                    }
                    self.modified = true;
                }
            }
            walk_stmt(self, stmt);
        }
    }

    let mut collector = EnumClassCollector {
        source,
        parsed,
        edits,
        modified: false,
    };
    walk_body(&mut collector, &parsed.syntax().body);
    collector.modified
}

fn collect_zoneinfo_datetime_edits(
    parsed: &Parsed<ModModule>,
    dt_names: &[String],
    time_names: &[String],
    edits: &mut Vec<SourceEdit>,
) -> Vec<&'static str> {
    struct ZiCallCollector<'a> {
        dt_names: &'a [String],
        time_names: &'a [String],
        edits: &'a mut Vec<SourceEdit>,
        used_helpers: Vec<&'static str>,
    }

    impl ZiCallCollector<'_> {
        fn mark_helper(&mut self, name: &'static str) {
            if !self.used_helpers.contains(&name) {
                self.used_helpers.push(name);
            }
        }

        fn is_dt_name(&self, name: &str) -> bool {
            self.dt_names.iter().any(|n| n == name)
        }

        fn is_time_name(&self, name: &str) -> bool {
            self.time_names.iter().any(|n| n == name)
        }
    }

    impl<'a> SourceOrderVisitor<'a> for ZiCallCollector<'_> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Call(call) = expr {
                let has_args =
                    !call.arguments.args.is_empty() || !call.arguments.keywords.is_empty();
                let tzinfo_kw = call
                    .arguments
                    .keywords
                    .iter()
                    .find(|kw| kw.arg.as_deref() == Some("tzinfo"))
                    .map(|kw| &kw.value);
                let tz_kw = call
                    .arguments
                    .keywords
                    .iter()
                    .find(|kw| kw.arg.as_deref() == Some("tz"))
                    .map(|kw| &kw.value);
                let has_starred_kw = call
                    .arguments
                    .keywords
                    .iter()
                    .any(|kw| kw.arg.is_none());

                let call_start = call.start().to_usize();
                let call_end = call.end().to_usize();
                let open_paren_pos = call.arguments.start().to_usize();

                let may_pass_zi_for = |kw_expr: Option<&Expr>, pos_idx: usize| -> bool {
                    if let Some(e) = kw_expr {
                        return !is_statically_non_zoneinfo(e);
                    }
                    if let Some(e) = call.arguments.args.get(pos_idx) {
                        return !is_statically_non_zoneinfo(e);
                    }
                    has_starred_kw
                };

                match &*call.func {
                    // `datetime(..., tzinfo=...)` or `time(..., tzinfo=...)` (including aliases)
                    Expr::Name(n)
                        if (self.is_dt_name(n.id.as_str())
                            && (tzinfo_kw.is_some() || call.arguments.args.len() >= 8)
                            && may_pass_zi_for(tzinfo_kw, 7))
                            || (self.is_time_name(n.id.as_str())
                                && (tzinfo_kw.is_some() || call.arguments.args.len() >= 5)
                                && may_pass_zi_for(tzinfo_kw, 4)) =>
                    {
                        self.mark_helper("_nc_zi_call");
                        self.edits.push(SourceEdit {
                            start: call_start,
                            end: call_start,
                            priority: call_end as i64,
                            replacement: "_nc_zi_call(".to_string(),
                        });
                        self.edits.push(SourceEdit {
                            start: call.func.end().to_usize(),
                            end: open_paren_pos + 1,
                            priority: 0,
                            replacement: ", ".to_string(),
                        });
                    }
                    Expr::Attribute(attr) => {
                        let attr_name = attr.attr.as_str();
                        let recv_end = attr.value.end().to_usize();
                        if (attr_name == "datetime"
                            && (tzinfo_kw.is_some() || call.arguments.args.len() >= 8)
                            && may_pass_zi_for(tzinfo_kw, 7))
                            || (attr_name == "time"
                                && (tzinfo_kw.is_some() || call.arguments.args.len() >= 5)
                                && may_pass_zi_for(tzinfo_kw, 4))
                        {
                            self.mark_helper("_nc_zi_call");
                            self.edits.push(SourceEdit {
                                start: call_start,
                                end: call_start,
                                priority: call_end as i64,
                                replacement: "_nc_zi_call(".to_string(),
                            });
                            self.edits.push(SourceEdit {
                                start: call.func.end().to_usize(),
                                end: open_paren_pos + 1,
                                priority: 0,
                                replacement: ", ".to_string(),
                            });
                        } else if attr_name == "now"
                            && has_args
                            && may_pass_zi_for(tz_kw, 0)
                        {
                            self.mark_helper("_nc_zi_now");
                            self.edits.push(SourceEdit {
                                start: call_start,
                                end: call_start,
                                priority: call_end as i64,
                                replacement: "_nc_zi_now(".to_string(),
                            });
                            self.edits.push(SourceEdit {
                                start: recv_end,
                                end: open_paren_pos + 1,
                                priority: 0,
                                replacement: ", ".to_string(),
                            });
                        } else if attr_name == "fromtimestamp"
                            && (tz_kw.is_some() || call.arguments.args.len() >= 2)
                            && may_pass_zi_for(tz_kw, 1)
                        {
                            self.mark_helper("_nc_zi_fromtimestamp");
                            self.edits.push(SourceEdit {
                                start: call_start,
                                end: call_start,
                                priority: call_end as i64,
                                replacement: "_nc_zi_fromtimestamp(".to_string(),
                            });
                            self.edits.push(SourceEdit {
                                start: recv_end,
                                end: open_paren_pos + 1,
                                priority: 0,
                                replacement: ", ".to_string(),
                            });
                        } else if attr_name == "combine"
                            && (tzinfo_kw.is_some() || call.arguments.args.len() >= 3)
                            && may_pass_zi_for(tzinfo_kw, 2)
                        {
                            self.mark_helper("_nc_zi_combine");
                            self.edits.push(SourceEdit {
                                start: call_start,
                                end: call_start,
                                priority: call_end as i64,
                                replacement: "_nc_zi_combine(".to_string(),
                            });
                            self.edits.push(SourceEdit {
                                start: recv_end,
                                end: open_paren_pos + 1,
                                priority: 0,
                                replacement: ", ".to_string(),
                            });
                        } else if attr_name == "astimezone"
                            && has_args
                            && may_pass_zi_for(tz_kw, 0)
                        {
                            self.mark_helper("_nc_zi_astimezone");
                            self.edits.push(SourceEdit {
                                start: call_start,
                                end: call_start,
                                priority: call_end as i64,
                                replacement: "_nc_zi_astimezone(".to_string(),
                            });
                            self.edits.push(SourceEdit {
                                start: recv_end,
                                end: open_paren_pos + 1,
                                priority: 0,
                                replacement: ", ".to_string(),
                            });
                        } else if attr_name == "replace"
                            && tzinfo_kw.is_some_and(|e| !is_statically_non_zoneinfo(e))
                        {
                            self.mark_helper("_nc_zi_replace");
                            self.edits.push(SourceEdit {
                                start: call_start,
                                end: call_start,
                                priority: call_end as i64,
                                replacement: "_nc_zi_replace(".to_string(),
                            });
                            self.edits.push(SourceEdit {
                                start: recv_end,
                                end: open_paren_pos + 1,
                                priority: 0,
                                replacement: ", ".to_string(),
                            });
                        }
                    }
                    _ => {}
                }
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = ZiCallCollector {
        dt_names,
        time_names,
        edits,
        used_helpers: Vec::new(),
    };
    walk_body(&mut collector, &parsed.syntax().body);
    collector.used_helpers
}

/// Collect local module aliases bound via `import sys` or `import sys as <alias>`.
fn collect_sys_aliases(module: &ModModule) -> Vec<String> {
    let mut sys_names = Vec::new();

    struct SysAliasFinder<'a> {
        sys_names: &'a mut Vec<String>,
    }

    impl<'a> SourceOrderVisitor<'a> for SysAliasFinder<'_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if let Stmt::Import(imp) = stmt {
                for alias in &imp.names {
                    if alias.name.as_str() == "sys" {
                        let local = alias
                            .asname
                            .as_ref()
                            .unwrap_or(&alias.name)
                            .as_str()
                            .to_string();
                        if !self.sys_names.contains(&local) {
                            self.sys_names.push(local);
                        }
                    }
                }
            }
            walk_stmt(self, stmt);
        }
    }

    let mut finder = SysAliasFinder {
        sys_names: &mut sys_names,
    };
    walk_body(&mut finder, &module.body);
    sys_names
}

/// Rewrite `Path.write_text(..., encoding=...)` and `Path.read_text(encoding=...)` calls
/// (only when extra positional or keyword arguments are passed) to `_nc_compat` helpers,
/// since upstream Monty's built-in `Path.{read,write}_text` reject keyword arguments.
fn collect_path_text_io_edits(
    parsed: &Parsed<ModModule>,
    edits: &mut Vec<SourceEdit>,
) -> Vec<&'static str> {
    struct PathTextIoCollector<'e> {
        edits: &'e mut Vec<SourceEdit>,
        used_helpers: Vec<&'static str>,
    }

    impl PathTextIoCollector<'_> {
        fn mark_helper(&mut self, name: &'static str) {
            if !self.used_helpers.contains(&name) {
                self.used_helpers.push(name);
            }
        }
    }

    impl<'a> SourceOrderVisitor<'a> for PathTextIoCollector<'_> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Call(call) = expr
                && let Expr::Attribute(attr) = &*call.func
            {
                let attr_name = attr.attr.as_str();
                let needs_write_compat = attr_name == "write_text"
                    && (!call.arguments.keywords.is_empty() || call.arguments.args.len() > 1);
                let needs_read_compat = attr_name == "read_text"
                    && (!call.arguments.keywords.is_empty() || !call.arguments.args.is_empty());

                if needs_write_compat || needs_read_compat {
                    let helper = if needs_write_compat {
                        "_nc_path_write_text"
                    } else {
                        "_nc_path_read_text"
                    };
                    self.mark_helper(helper);
                    let call_start = call.start().to_usize();
                    let call_end = call.end().to_usize();
                    let recv_end = attr.value.end().to_usize();
                    let open_paren_pos = call.arguments.start().to_usize();
                    self.edits.push(SourceEdit {
                        start: call_start,
                        end: call_start,
                        priority: call_end as i64,
                        replacement: format!("{helper}("),
                    });
                    self.edits.push(SourceEdit {
                        start: recv_end,
                        end: open_paren_pos + 1,
                        priority: 0,
                        replacement: ", ".to_string(),
                    });
                }
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = PathTextIoCollector {
        edits,
        used_helpers: Vec::new(),
    };
    walk_body(&mut collector, &parsed.syntax().body);
    collector.used_helpers
}

/// Rewrite missing Monty `sys` CLI members (`sys.exit`, `sys.stdin`, `sys.stdout.write`,
/// `sys.stdout.buffer.write`, `sys.stderr.write`, `sys.stderr.buffer.write`) to `_nc_compat`
/// helpers when `sys` is imported.
fn collect_sys_compat_edits(
    parsed: &Parsed<ModModule>,
    sys_names: &[String],
    edits: &mut Vec<SourceEdit>,
) -> Vec<&'static str> {
    if sys_names.is_empty() {
        return Vec::new();
    }

    struct SysCompatCollector<'a, 'e> {
        sys_names: &'a [String],
        edits: &'e mut Vec<SourceEdit>,
        used_helpers: Vec<&'static str>,
    }

    impl SysCompatCollector<'_, '_> {
        fn is_sys_name(&self, name: &str) -> bool {
            self.sys_names.iter().any(|s| s == name)
        }

        fn mark_helper(&mut self, name: &'static str) {
            if !self.used_helpers.contains(&name) {
                self.used_helpers.push(name);
            }
        }

        fn match_sys_call_helper(&self, func: &Expr) -> Option<&'static str> {
            let Expr::Attribute(outer) = func else {
                return None;
            };
            match outer.attr.as_str() {
                "exit" => match &*outer.value {
                    Expr::Name(n) if self.is_sys_name(n.id.as_str()) => Some("_nc_sys_exit"),
                    _ => None,
                },
                "write" => match &*outer.value {
                    Expr::Attribute(mid) => match mid.attr.as_str() {
                        "stdout" => match &*mid.value {
                            Expr::Name(n) if self.is_sys_name(n.id.as_str()) => {
                                Some("_nc_sys_stdout_write")
                            }
                            _ => None,
                        },
                        "stderr" => match &*mid.value {
                            Expr::Name(n) if self.is_sys_name(n.id.as_str()) => {
                                Some("_nc_sys_stderr_write")
                            }
                            _ => None,
                        },
                        "buffer" => match &*mid.value {
                            Expr::Attribute(inner)
                                if matches!(&*inner.value, Expr::Name(n) if self.is_sys_name(n.id.as_str())) =>
                            {
                                match inner.attr.as_str() {
                                    "stdout" => Some("_nc_sys_stdout_buffer_write"),
                                    "stderr" => Some("_nc_sys_stderr_buffer_write"),
                                    _ => None,
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            }
        }
    }

    impl<'a> SourceOrderVisitor<'a> for SysCompatCollector<'_, '_> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Call(call) = expr
                && let Some(helper) = self.match_sys_call_helper(&call.func)
            {
                self.mark_helper(helper);
                self.edits.push(SourceEdit {
                    start: call.func.start().to_usize(),
                    end: call.func.end().to_usize(),
                    priority: 0,
                    replacement: helper.to_string(),
                });
                // Recurse into arguments only (func span is already replaced).
                for arg in &call.arguments.args {
                    self.visit_expr(arg);
                }
                for kw in &call.arguments.keywords {
                    self.visit_expr(&kw.value);
                }
                return;
            }
            if let Expr::Attribute(attr) = expr
                && attr.ctx.is_load()
                && attr.attr.as_str() == "stdin"
                && matches!(&*attr.value, Expr::Name(n) if self.is_sys_name(n.id.as_str()))
            {
                self.mark_helper("_nc_sys_stdin");
                self.edits.push(SourceEdit {
                    start: attr.start().to_usize(),
                    end: attr.end().to_usize(),
                    priority: 0,
                    replacement: "_nc_sys_stdin()".to_string(),
                });
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = SysCompatCollector {
        sys_names,
        edits,
        used_helpers: Vec::new(),
    };
    walk_body(&mut collector, &parsed.syntax().body);
    collector.used_helpers
}

/// Inject Nanocell's built-in Python polyfills lazily into scripts and imported `.py` modules:
/// - `bytearray` (absent from upstream Monty)
/// - `enum` class member collection & `isinstance`/`issubclass` unwrapping (Monty lacks metaclasses / `cls.__dict__`)
/// - `zoneinfo` <-> `datetime` / `time` interoperability (Monty's `datetime` only accepts fixed-offset `timezone`)
/// - `Path.{read,write}_text` keyword arguments and `sys.{exit,stdin,stdout.write,stderr.write}` CLI helpers
pub(super) fn inject_monty_builtin_polyfills<'a>(
    source: &'a str,
    module_name: Option<&str>,
) -> Cow<'a, str> {
    let may_need_bytearray = module_name != Some("bytearray") && source.contains("bytearray");
    let may_need_enum = module_name != Some("enum")
        && (source.contains("enum")
            || source.contains("Enum")
            || source.contains("Flag")
            || source.contains("HTTPStatus")
            || source.contains("HTTPMethod"));
    let may_need_zi = module_name != Some("zoneinfo")
        && (source.contains("tzinfo")
            || source.contains("astimezone")
            || source.contains("ZoneInfo")
            || source.contains("zoneinfo")
            || source.contains(".now(")
            || source.contains(".fromtimestamp(")
            || source.contains(".combine("));
    let may_need_path_compat = module_name != Some("_nc_compat")
        && (source.contains(".write_text(") || source.contains(".read_text("));
    let may_need_sys_compat = module_name != Some("_nc_compat")
        && source.contains("sys")
        && (source.contains(".exit")
            || source.contains(".stdin")
            || source.contains(".stdout")
            || source.contains(".stderr"));

    if !may_need_bytearray
        && !may_need_enum
        && !may_need_zi
        && !may_need_path_compat
        && !may_need_sys_compat
    {
        return Cow::Borrowed(source);
    }

    let Ok(parsed) = parse_module(source) else {
        return Cow::Borrowed(source);
    };
    let module = parsed.syntax();

    let mut prelude_stmts: Vec<String> = Vec::new();
    let mut edits: Vec<SourceEdit> = Vec::new();

    // 1. `bytearray` builtin polyfill
    if may_need_bytearray
        && !module_binds_top_level_name(module, "bytearray")
        && module_loads_name(module, "bytearray")
    {
        prelude_stmts.push("from bytearray import bytearray".to_string());
    }

    // 2. `enum` class support
    if may_need_enum {
        let imports_enum = module_imports_module(module, "enum");
        let imports_http = module_imports_module(module, "http");
        let enum_classes_rewritten = if imports_enum {
            collect_enum_class_edits(source, &parsed, &mut edits)
        } else {
            false
        };
        if enum_classes_rewritten || imports_enum || imports_http {
            let mut enum_imports = Vec::new();
            if enum_classes_rewritten {
                enum_imports.push("_nc_enum_class");
                enum_imports.push("_nc_enum_base");
            }
            if !module_binds_top_level_name(module, "isinstance")
                && module_loads_name(module, "isinstance")
            {
                enum_imports.push("_nc_isinstance as isinstance");
            }
            if !module_binds_top_level_name(module, "issubclass")
                && module_loads_name(module, "issubclass")
            {
                enum_imports.push("_nc_issubclass as issubclass");
            }
            if !enum_imports.is_empty() {
                prelude_stmts.push(format!("from enum import {}", enum_imports.join(", ")));
            }
        }
    }

    // 3. `zoneinfo` <-> `datetime`/`time` interop
    if may_need_zi {
        let (dt_names, time_names) = collect_datetime_aliases(module);
        let zi_helpers = collect_zoneinfo_datetime_edits(&parsed, &dt_names, &time_names, &mut edits);
        if !zi_helpers.is_empty() {
            prelude_stmts.push(format!("from zoneinfo import {}", zi_helpers.join(", ")));
        }
    }

    // 4. `Path.{read,write}_text` keyword arguments & `sys` CLI compatibility helpers
    let mut compat_helpers: Vec<&'static str> = Vec::new();
    if may_need_path_compat {
        for h in collect_path_text_io_edits(&parsed, &mut edits) {
            if !compat_helpers.contains(&h) {
                compat_helpers.push(h);
            }
        }
    }
    if may_need_sys_compat {
        let sys_names = collect_sys_aliases(module);
        for h in collect_sys_compat_edits(&parsed, &sys_names, &mut edits) {
            if !compat_helpers.contains(&h) {
                compat_helpers.push(h);
            }
        }
    }
    if !compat_helpers.is_empty() {
        prelude_stmts.push(format!(
            "from _nc_compat import {}",
            compat_helpers.join(", ")
        ));
    }

    if prelude_stmts.is_empty() && edits.is_empty() {
        return Cow::Borrowed(source);
    }

    if !prelude_stmts.is_empty() {
        let Some((insert_at, inline_semi)) = find_python_prelude_insert_point(&parsed) else {
            return Cow::Borrowed(source);
        };
        let prelude = if inline_semi {
            format!("{}; ", prelude_stmts.join("; "))
        } else {
            format!("{}\n", prelude_stmts.join("\n"))
        };
        edits.push(SourceEdit {
            start: insert_at,
            end: insert_at,
            priority: i64::MAX,
            replacement: prelude,
        });
    }

    // Sort edits by start offset ascending; for ties at the same start offset, higher priority first.
    edits.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| b.priority.cmp(&a.priority))
            .then_with(|| a.end.cmp(&b.end))
    });

    let mut out = String::with_capacity(source.len() + 256);
    let mut cursor = 0usize;
    for edit in edits {
        if edit.start < cursor || edit.end < edit.start || edit.end > source.len() {
            // Defensive guard against unexpected overlap: fall back to unchanged source.
            return Cow::Borrowed(source);
        }
        out.push_str(&source[cursor..edit.start]);
        out.push_str(&edit.replacement);
        cursor = edit.end;
    }
    out.push_str(&source[cursor..]);
    Cow::Owned(out)
}
