use super::*;
use nanocell_engine::strip_host_brackets;

// ==================== Shared Async HTTP/HTTPS Client (hyper + tokio-rustls) ====================

trait AsyncStream: AsyncRead + AsyncWrite + Send + Sync + Unpin + 'static {}
impl<T> AsyncStream for T where T: AsyncRead + AsyncWrite + Send + Sync + Unpin + 'static {}

/// Minimal adapter bridging Tokio `AsyncRead`/`AsyncWrite` to Hyper 1's `hyper::rt` traits.
struct TokioIo<T>(T);

impl<T: AsyncRead + Unpin> hyper::rt::Read for TokioIo<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        mut buf: hyper::rt::ReadBufCursor<'_>,
    ) -> Poll<std::io::Result<()>> {
        // SAFETY: `ReadBuf::uninit` only writes initialized bytes and advances `filled` via `buf.advance`.
        let filled = unsafe {
            let mut tbuf = ReadBuf::uninit(buf.as_mut());
            match Pin::new(&mut self.0).poll_read(cx, &mut tbuf) {
                Poll::Ready(Ok(())) => tbuf.filled().len(),
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Pending => return Poll::Pending,
            }
        };
        // SAFETY: `poll_read` initialized `filled` bytes in `buf.as_mut()`.
        unsafe {
            buf.advance(filled);
        }
        Poll::Ready(Ok(()))
    }
}

impl<T: AsyncWrite + Unpin> hyper::rt::Write for TokioIo<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

pub(crate) fn is_loopback_host(host: &str) -> bool {
    let bare = strip_host_brackets(host).to_ascii_lowercase();
    bare == "localhost" || bare == "127.0.0.1" || bare == "::1"
}

pub(super) fn should_bypass_proxy_with_list(host: &str, raw: &str) -> bool {
    if raw.trim().is_empty() {
        return false;
    }
    let h = strip_host_brackets(host.trim()).to_ascii_lowercase();
    for item in raw.split(',') {
        let token = strip_host_brackets(item.trim()).to_ascii_lowercase();
        if token.is_empty() {
            continue;
        }
        if token == "*" {
            return true;
        }
        let stripped = token.trim_start_matches('.');
        if h == stripped || h.ends_with(&format!(".{stripped}")) {
            return true;
        }
    }
    false
}

pub(super) fn resolve_proxy_for(
    url: &url::Url,
    bypass_loopback: bool,
) -> Option<ParsedHttpProxy> {
    let host = url.host_str()?;
    if bypass_loopback && is_loopback_host(host) {
        return None;
    }
    let no_proxy = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default();
    if should_bypass_proxy_with_list(host, &no_proxy) {
        return None;
    }
    let raw = if url.scheme() == "https" {
        std::env::var("HTTPS_PROXY")
            .or_else(|_| std::env::var("https_proxy"))
            .or_else(|_| std::env::var("HTTP_PROXY"))
            .or_else(|_| std::env::var("http_proxy"))
            .ok()
    } else {
        std::env::var("HTTP_PROXY")
            .or_else(|_| std::env::var("http_proxy"))
            .ok()
    }?;
    parse_http_proxy(raw.trim()).ok()
}

pub(crate) struct HttpRequestOptions<'a> {
    pub method: &'a str,
    pub range_header: Option<&'a str>,
    pub user_agent: &'a str,
    pub timeout: Duration,
    pub bypass_loopback_proxy: bool,
}

/// Shared HTTP/1.1 + rustls + HTTP-proxy CONNECT client with caller-supplied URL & redirect
/// validation, reused by both artifact downloads and lazy EROFS range fetches.
pub(crate) async fn send_http_request<V, R>(
    raw_url: &str,
    opts: HttpRequestOptions<'_>,
    validate_url: V,
    validate_redirect: R,
) -> std::io::Result<http::Response<hyper::body::Incoming>>
where
    V: Fn(&str) -> std::io::Result<url::Url>,
    R: Fn(bool, &str) -> std::io::Result<url::Url>,
{
    let mut current = validate_url(raw_url)?;
    let initial_was_https = current.scheme() == "https";

    for _ in 0..=MAX_REDIRECTS {
        let use_tls = current.scheme() == "https";
        let host = current
            .host_str()
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("URL missing host: {current}"),
                )
            })?
            .to_string();
        let connect_host = strip_host_brackets(&host);
        let port = current
            .port_or_known_default()
            .unwrap_or(if use_tls { 443 } else { 80 });
        let authority = format!("{host}:{port}");
        let proxy = resolve_proxy_for(&current, opts.bypass_loopback_proxy);

        let connect_fut = async {
            let stream: Box<dyn AsyncStream> = match (&proxy, use_tls) {
                (Some(p), true) => {
                    let tcp = establish_http_connect_tunnel(p, &authority)
                        .await
                        .map_err(|e| {
                            std::io::Error::other(format!("HTTP proxy CONNECT to {authority} failed: {e}"))
                        })?;
                    let connector = build_tls_connector()
                        .map_err(|e| std::io::Error::other(format!("TLS connector init failed: {e}")))?;
                    let server_name = tls_server_name_from_host(&host).map_err(|e| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            format!("invalid TLS server name {host:?}: {e}"),
                        )
                    })?;
                    Box::new(connector.connect(server_name, tcp).await?)
                }
                (Some(p), false) => Box::new(
                    TcpStream::connect((strip_host_brackets(p.host.as_str()), p.port)).await?,
                ),
                (None, true) => {
                    let tcp = TcpStream::connect((connect_host, port)).await?;
                    let connector = build_tls_connector()
                        .map_err(|e| std::io::Error::other(format!("TLS connector init failed: {e}")))?;
                    let server_name = tls_server_name_from_host(&host).map_err(|e| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            format!("invalid TLS server name {host:?}: {e}"),
                        )
                    })?;
                    Box::new(connector.connect(server_name, tcp).await?)
                }
                (None, false) => Box::new(TcpStream::connect((connect_host, port)).await?),
            };

            let (sender, conn) = hyper::client::conn::http1::Builder::new()
                .handshake(TokioIo(stream))
                .await
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::ConnectionReset, e.to_string()))?;
            Ok::<_, std::io::Error>((sender, conn))
        };

        let (mut sender, conn) = tokio::time::timeout(opts.timeout, connect_fut)
            .await
            .map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("timed out connecting to {current}"),
                )
            })??;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let target_uri = if proxy.is_some() && !use_tls {
            current.as_str().to_string()
        } else {
            match current.query() {
                Some(q) => format!("{}?{q}", current.path()),
                None => current.path().to_string(),
            }
        };
        let host_header = match current.port() {
            Some(p) => format!("{host}:{p}"),
            None => host.clone(),
        };
        let mut req_builder = Request::builder()
            .method(opts.method)
            .uri(target_uri)
            .header("Host", host_header)
            .header("User-Agent", opts.user_agent)
            .header("Connection", "close");
        if let Some(range) = opts.range_header {
            req_builder = req_builder.header("Range", range);
        }
        if let Some(auth) = proxy
            .as_ref()
            .filter(|_| !use_tls)
            .and_then(|p| p.basic_auth.as_deref())
        {
            req_builder = req_builder.header("Proxy-Authorization", auth);
        }
        let req = req_builder
            .body(Empty::<Bytes>::new())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
        let resp = tokio::time::timeout(opts.timeout, sender.send_request(req))
            .await
            .map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("HTTP request to {current} timed out"),
                )
            })?
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::ConnectionReset, e.to_string()))?;

        let status = resp.status();
        if status.is_redirection()
            && let Some(loc) = resp
                .headers()
                .get(http::header::LOCATION)
                .and_then(|v| v.to_str().ok())
        {
            let next = current.join(loc).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("invalid redirect location {loc:?}: {e}"),
                )
            })?;
            current = validate_redirect(initial_was_https, next.as_str())?;
            continue;
        }
        return Ok(resp);
    }
    Err(std::io::Error::other(format!(
        "too many redirects requesting {raw_url}"
    )))
}

async fn send_artifact_http_request(
    raw_url: &str,
    method: &str,
    range_header: Option<&str>,
) -> Result<http::Response<hyper::body::Incoming>> {
    send_http_request(
        raw_url,
        HttpRequestOptions {
            method,
            range_header,
            user_agent: "nanocell-os/0.3",
            timeout: HTTP_TIMEOUT,
            bypass_loopback_proxy: false,
        },
        |u| validate_remote_url(u).map_err(std::io::Error::other),
        |https, next| validate_redirect_url(https, next).map_err(std::io::Error::other),
    )
    .await
    .map_err(|e| format_err!("{e}"))
}

pub(super) async fn open_http_get(raw_url: &str) -> Result<http::Response<hyper::body::Incoming>> {
    let resp = send_artifact_http_request(raw_url, "GET", None).await?;
    let status = resp.status();
    if status != StatusCode::OK {
        bail!("GET {raw_url} failed with HTTP {status}");
    }
    Ok(resp)
}

/// Probe whether `raw_url` supports HTTP byte-range reads (`Accept-Ranges: bytes` + valid
/// `Content-Length`, or `206 Partial Content` on `Range: bytes=0-0` when `HEAD` returns 405/501).
///
/// Returns `Ok(Some(total_size))` when byte-range serving is confirmed and consistent with
/// `expected_size`, or `Ok(None)` when the server does not advertise byte ranges or reports a
/// missing/mismatched size so callers can cleanly fall back to full file download.
pub(super) async fn probe_http_range_support(
    raw_url: &str,
    expected_size: Option<u64>,
) -> Result<Option<u64>> {
    let resp = send_artifact_http_request(raw_url, "HEAD", None).await?;
    let status = resp.status();
    if status.is_success() {
        let accepts_bytes = resp
            .headers()
            .get_all(http::header::ACCEPT_RANGES)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|s| s.split(','))
            .any(|tok| tok.trim().eq_ignore_ascii_case("bytes"));
        if !accepts_bytes {
            return Ok(None);
        }
        let Some(total) = resp
            .headers()
            .get(http::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n > 0 && n <= MAX_DISTRO_BYTES)
        else {
            return Ok(None);
        };
        if expected_size.is_some_and(|exp| total != exp) {
            return Ok(None);
        }
        return Ok(Some(total));
    }

    if status == StatusCode::METHOD_NOT_ALLOWED || status == StatusCode::NOT_IMPLEMENTED {
        let range_resp = send_artifact_http_request(raw_url, "GET", Some("bytes=0-0")).await?;
        if range_resp.status() == StatusCode::PARTIAL_CONTENT
            && let Some(cr) = range_resp
                .headers()
                .get(http::header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
            && cr.starts_with("bytes 0-0/")
            && let Some((_, total_str)) = cr.rsplit_once('/')
            && let Ok(total) = total_str.trim().parse::<u64>()
            && total > 0
            && total <= MAX_DISTRO_BYTES
            && expected_size.is_none_or(|exp| total == exp)
        {
            return Ok(Some(total));
        }
    }

    Ok(None)
}

pub(super) async fn fetch_text(url: &str) -> Result<String> {
    let mut resp = open_http_get(url).await?;
    let mut buf = Vec::new();
    while let Some(frame) = tokio::time::timeout(HTTP_TIMEOUT, resp.body_mut().frame())
        .await
        .map_err(|_| format_err!("timed out reading {url}"))?
    {
        let frame = frame?;
        if let Some(chunk) = frame.data_ref() {
            if buf.len().saturating_add(chunk.len()) > MAX_INDEX_BYTES {
                bail!("response from {url} exceeded {MAX_INDEX_BYTES} bytes");
            }
            buf.extend_from_slice(chunk);
        }
    }
    String::from_utf8(buf).map_err(|e| format_err!("invalid UTF-8 response from {url}: {e}"))
}

pub(super) async fn download_file_verified(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    expected_size: Option<u64>,
    max_bytes: u64,
) -> Result<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let mut tmp = tempfile::Builder::new()
        .prefix(".nanocell-part-")
        .tempfile_in(parent)?;
    let limit = expected_size.unwrap_or(max_bytes).min(max_bytes);
    let mut resp = open_http_get(url).await?;
    let mut hasher = Sha256::new();
    let mut written = 0u64;

    while let Some(frame) = tokio::time::timeout(HTTP_TIMEOUT, resp.body_mut().frame())
        .await
        .map_err(|_| format_err!("timed out downloading {url}"))?
    {
        let frame = frame?;
        if let Some(chunk) = frame.data_ref() {
            written = written.saturating_add(chunk.len() as u64);
            if written > limit {
                bail!("{url}: download exceeded size limit ({limit} bytes)");
            }
            tmp.as_file_mut().write_all(chunk)?;
            hasher.update(chunk);
        }
    }
    tmp.as_file_mut().sync_all()?;

    if let Some(exp) = expected_size
        && written != exp
    {
        bail!("{url}: downloaded {written} bytes, expected {exp}");
    }
    let got = bytes_to_hex(&hasher.finalize());
    if !got.eq_ignore_ascii_case(expected_sha256) {
        bail!("{url}: SHA-256 mismatch (got {got}, expected {expected_sha256})");
    }
    tmp.persist(dest)
        .map_err(|e| format_err!("persist {}: {}", dest.display(), e.error))?;
    Ok(())
}

