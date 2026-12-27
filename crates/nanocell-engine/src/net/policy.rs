//! Outbound WASI HTTP policy enforcement for `nanocell-engine` (L1).
//!
//! Core policy, CIDR/domain matching, SSRF filtering, proxy parsing, CONNECT tunneling, and
//! TLS connector caching live in [`nanocell_common::net`] and are re-exported here for
//! backwards compatibility.

use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use bytes::Bytes;
use http::uri::Scheme;
use http::{Request, Response};
use http_body::Body;
use http_body_util::BodyExt;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use wasmtime_wasi_http::io::TokioIo;
use wasmtime_wasi_http::{Error as HttpError, RequestOptions, WasiBody};

pub use nanocell_common::net::{
    DomainPattern, IpCidr, NetError, NetworkBlockTracker, NetworkDeniedReason, NetworkPolicy,
    ParsedHttpProxy, build_tls_connector, establish_http_connect_tunnel,
    establish_http_connect_tunnel_sync, is_private_or_reserved_ip, legacy_network_policy,
    parse_http_proxy, strip_host_brackets, tls_server_name_from_host, unwrap_mapped_ip,
};
use nanocell_common::net::{connect_any, format_target_authority};

fn net_error_to_http_error(err: NetError) -> HttpError {
    match err {
        NetError::RequestDenied => HttpError::HttpRequestDenied,
        NetError::DestinationIpProhibited => HttpError::DestinationIpProhibited,
        NetError::DestinationNotFound => HttpError::DestinationNotFound,
        NetError::ProtocolError => HttpError::HttpProtocolError,
        NetError::ConnectionTerminated => HttpError::ConnectionTerminated,
        NetError::InvalidDnsName(e) => HttpError::InvalidDnsNameError(e),
        NetError::TlsProtocolError => HttpError::TlsProtocolError,
        NetError::Connect(e) => HttpError::Connect(e),
    }
}

trait TokioStream: AsyncRead + AsyncWrite + Send + Sync + Unpin + 'static {
    fn boxed(self) -> Box<dyn TokioStream>
    where
        Self: Sized,
    {
        Box::new(self)
    }
}
impl<T> TokioStream for T where T: AsyncRead + AsyncWrite + Send + Sync + Unpin + 'static {}

/// Send an outgoing WASI HTTP request enforcing [`NetworkPolicy`] with DNS-pinned dialing
/// and optional HTTP proxy tunneling.
pub async fn send_request_with_policy(
    policy: Arc<NetworkPolicy>,
    req: Request<WasiBody>,
    options: Option<RequestOptions>,
) -> Result<
    (
        Response<WasiBody>,
        Box<dyn Future<Output = Result<(), HttpError>> + Send>,
    ),
    HttpError,
> {
    send_request_with_policy_tracked(policy, None, req, options).await
}

/// Send an outgoing WASI HTTP request enforcing [`NetworkPolicy`] and recording any policy
/// denials into `tracker`.
pub async fn send_request_with_policy_tracked(
    policy: Arc<NetworkPolicy>,
    tracker: Option<Arc<NetworkBlockTracker>>,
    mut req: Request<WasiBody>,
    options: Option<RequestOptions>,
) -> Result<
    (
        Response<WasiBody>,
        Box<dyn Future<Output = Result<(), HttpError>> + Send>,
    ),
    HttpError,
> {
    let uri = req.uri().clone();
    let scheme = uri.scheme().cloned().unwrap_or(Scheme::HTTPS);
    if scheme != Scheme::HTTP && scheme != Scheme::HTTPS {
        return Err(HttpError::HttpProtocolError);
    }
    let use_tls = scheme == Scheme::HTTPS;
    let authority = uri.authority().ok_or(HttpError::HttpRequestUriInvalid)?;
    let host = authority.host().to_string();
    let port = authority.port_u16().unwrap_or(if use_tls { 443 } else { 80 });
    let target_authority = format_target_authority(&host, port);

    if !policy.allow_network {
        if let Some(t) = tracker.as_deref() {
            t.record(&target_authority, &NetworkDeniedReason::NetworkDisabled);
        }
        return Err(HttpError::HttpRequestDenied);
    }

    let connect_timeout = options
        .and_then(|r| r.connect_timeout)
        .unwrap_or(Duration::from_secs(60));
    let first_byte_timeout = options
        .and_then(|r| r.first_byte_timeout)
        .unwrap_or(Duration::from_secs(60));
    let between_bytes_timeout = options
        .and_then(|r| r.between_bytes_timeout)
        .unwrap_or(Duration::from_secs(60));

    let proxy = match policy.proxy_url.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => Some(parse_http_proxy(raw).map_err(net_error_to_http_error)?),
        _ => None,
    };

    let using_http_proxy_plaintext = proxy.is_some() && !use_tls;

    // DNS resolution + policy validation + TCP/TLS/HTTP handshake are all bounded by `connect_timeout`.
    let tracker_ref = tracker.as_deref();
    let connect_fut = async {
        let validated_addrs = policy
            .resolve_and_validate_tracked(&host, port, tracker_ref, proxy.is_some())
            .await
            .map_err(net_error_to_http_error)?;

        let tcp = match &proxy {
            None => connect_any(&validated_addrs)
                .await
                .map_err(net_error_to_http_error)?,
            Some(p) if use_tls => establish_http_connect_tunnel(p, &target_authority)
                .await
                .map_err(net_error_to_http_error)?,
            Some(p) => TcpStream::connect((p.host.as_str(), p.port))
                .await
                .map_err(HttpError::Connect)?,
        };
        let stream: Box<dyn TokioStream> = if use_tls {
            let connector = build_tls_connector().map_err(net_error_to_http_error)?;
            let server_name =
                tls_server_name_from_host(&host).map_err(net_error_to_http_error)?;
            connector
                .connect(server_name, tcp)
                .await
                .map_err(HttpError::Tls)?
                .boxed()
        } else {
            tcp.boxed()
        };

        hyper::client::conn::http1::Builder::new()
            .handshake(TokioIo::new(stream))
            .await
            .map_err(HttpError::from)
    };

    let (mut sender, conn) = tokio::time::timeout(connect_timeout, connect_fut)
        .await
        .map_err(|_| HttpError::ConnectionTimeout)??;

    if using_http_proxy_plaintext {
        if let Some(auth) = proxy.as_ref().and_then(|p| p.basic_auth.as_ref())
            && let Ok(hv) = http::header::HeaderValue::from_str(auth)
        {
            req.headers_mut()
                .insert(http::header::PROXY_AUTHORIZATION, hv);
        }
    } else {
        let path_and_query = req
            .uri()
            .path_and_query()
            .map(|p| p.as_str())
            .unwrap_or("/");
        if let Ok(relative) = http::Uri::builder().path_and_query(path_and_query).build() {
            *req.uri_mut() = relative;
        }
    }

    let send = async move {
        struct IncomingResponseBody {
            incoming: hyper::body::Incoming,
            timeout: tokio::time::Interval,
        }
        impl Body for IncomingResponseBody {
            type Data = Bytes;
            type Error = HttpError;

            fn poll_frame(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
                match Pin::new(&mut self.as_mut().incoming).poll_frame(cx) {
                    Poll::Ready(None) => Poll::Ready(None),
                    Poll::Ready(Some(Err(err))) => {
                        let mapped = if err.is_timeout() {
                            HttpError::HttpResponseTimeout
                        } else {
                            HttpError::from(err)
                        };
                        Poll::Ready(Some(Err(mapped)))
                    }
                    Poll::Ready(Some(Ok(frame))) => {
                        self.timeout.reset();
                        Poll::Ready(Some(Ok(frame)))
                    }
                    Poll::Pending => {
                        ready!(self.timeout.poll_tick(cx));
                        Poll::Ready(Some(Err(HttpError::ConnectionReadTimeout)))
                    }
                }
            }

            fn is_end_stream(&self) -> bool {
                self.incoming.is_end_stream()
            }

            fn size_hint(&self) -> http_body::SizeHint {
                self.incoming.size_hint()
            }
        }

        let res = tokio::time::timeout(first_byte_timeout, sender.send_request(req))
            .await
            .map_err(|_| HttpError::ConnectionReadTimeout)?
            .map_err(HttpError::from)?;
        let interval_dur = if between_bytes_timeout.is_zero() {
            Duration::from_nanos(1)
        } else {
            between_bytes_timeout
        };
        let mut timeout = tokio::time::interval(interval_dur);
        timeout.reset();
        Ok::<_, HttpError>(res.map(|incoming| IncomingResponseBody { incoming, timeout }))
    };

    let mut send = pin!(send);
    let mut conn = Some(conn);
    let res = core::future::poll_fn(|cx| match send.as_mut().poll(cx) {
        Poll::Ready(Ok(res)) => Poll::Ready(Ok(res)),
        Poll::Ready(Err(err)) => Poll::Ready(Err(err)),
        Poll::Pending => {
            let Some(fut) = conn.as_mut() else {
                return Poll::Pending;
            };
            let res = ready!(Pin::new(fut).poll(cx));
            conn = None;
            match res {
                Ok(()) => send.as_mut().poll(cx),
                Err(err) => Poll::Ready(Err(HttpError::from(err))),
            }
        }
    })
    .await?;

    let io_fut: Box<dyn Future<Output = Result<(), HttpError>> + Send> = Box::new(async move {
        let Some(conn) = conn.take() else {
            return Ok(());
        };
        if let Err(err) = conn.await {
            if err.is_timeout() {
                return Err(HttpError::HttpResponseTimeout);
            }
            return Err(err.into());
        }
        Ok(())
    });

    Ok((res.map(BodyExt::boxed_unsync), io_fut))
}
