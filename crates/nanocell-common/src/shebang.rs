//! Pure-POSIX inline non-shell shebang wrapper shared between `nanocell-os` and `nanocell-core`.

use std::borrow::Cow;

#[inline]
fn is_shell_interpreter(cmd: &str) -> bool {
    matches!(
        cmd,
        "sh" | "bash" | "dash" | "ash" | "zsh" | "ksh" | "brush" | "nanocell"
    )
}

#[inline]
fn command_basename(token: &str) -> &str {
    match token.rfind('/') {
        Some(idx) => &token[idx + 1..],
        None => token,
    }
}

#[inline]
fn is_env_assignment(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Wrap a non-shell inline shebang script (such as `#!/usr/bin/env python3` or
/// `#!/usr/bin/node`) into a temporary executable POSIX wrapper script so POSIX OS Sandbox
/// shells (`bash`/`sh`) execute it identically to Core Sandbox.
///
/// Returns `None` when `script` has no shebang, uses a Nanocell routing directive (`#!os` /
/// `#!core`), or already targets a standard shell interpreter.
pub fn wrap_non_shell_shebang_script(script: &str) -> Option<String> {
    let rest = script.strip_prefix("#!")?;
    let first_line = rest
        .split('\n')
        .next()
        .unwrap_or("")
        .trim_end_matches('\r')
        .trim();
    if first_line.is_empty() || first_line == "core" || first_line == "os" {
        return None;
    }
    let mut iter = first_line.split_ascii_whitespace();
    let mut cmd = command_basename(iter.next()?);
    if cmd == "env" {
        let mut end_of_opts = false;
        let mut resolved = None;
        while let Some(tok) = iter.next() {
            if !end_of_opts {
                if tok == "--" {
                    end_of_opts = true;
                    continue;
                }
                if matches!(tok, "-u" | "-C" | "--unset" | "--chdir") {
                    let _ = iter.next();
                    continue;
                }
                if tok.starts_with('-') {
                    continue;
                }
            }
            if is_env_assignment(tok) {
                continue;
            }
            resolved = Some(command_basename(tok));
            break;
        }
        cmd = resolved?;
    }
    if cmd.is_empty() || is_shell_interpreter(cmd) {
        return None;
    }

    // Strip trailing `\r` from the shebang line so Linux `execve` never sees `python3\r` (`ENOENT`).
    let normalized_script: Cow<'_, str> = match script.find('\n') {
        Some(nl_idx) => {
            if let Some(stripped) = script[..nl_idx].strip_suffix('\r') {
                Cow::Owned(format!("{stripped}{}", &script[nl_idx..]))
            } else {
                Cow::Borrowed(script)
            }
        }
        None => Cow::Borrowed(script.strip_suffix('\r').unwrap_or(script)),
    };

    let mut delim = "NANOCELL_SHEBANG_EOF".to_string();
    while normalized_script.contains(&delim) {
        delim.push_str("_X");
    }
    let trailing_nl = if normalized_script.ends_with('\n') {
        ""
    } else {
        "\n"
    };
    Some(format!(
        "__nc_sb=$(mktemp \"${{TMPDIR:-/tmp}}/nanocell-sb-XXXXXX\" </dev/null 2>/dev/null || mktemp \"$PWD/.nanocell-sb-XXXXXX\" </dev/null) || exit 1\n\
cat > \"$__nc_sb\" <<'{delim}'\n\
{normalized_script}{trailing_nl}{delim}\n\
chmod +x \"$__nc_sb\" </dev/null\n\
\"$__nc_sb\" \"$@\"\n\
__nc_rc=$?\n\
rm -f \"$__nc_sb\" </dev/null\n\
exit $__nc_rc\n"
    ))
}
