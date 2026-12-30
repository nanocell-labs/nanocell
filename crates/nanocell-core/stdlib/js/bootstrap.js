// Nanocell Core Sandbox QuickJS VFS stdlib bootstrap (/usr/lib/nanocell/js/bootstrap.js)
import {
  TextEncoder,
  TextDecoder,
  btoa,
  atob,
  DOMException,
  AbortSignal,
  AbortController,
  URLSearchParams,
  URL,
  Headers,
  Request,
  Response,
  fetch,
  crypto,
} from './web.js';
import { Buffer } from './buffer.js';
import { EventEmitter } from './events.js';

globalThis.TextEncoder = TextEncoder;
globalThis.TextDecoder = TextDecoder;
globalThis.btoa = btoa;
globalThis.atob = atob;
globalThis.DOMException = DOMException;
globalThis.AbortSignal = AbortSignal;
globalThis.AbortController = AbortController;
globalThis.URLSearchParams = URLSearchParams;
globalThis.URL = URL;
globalThis.Headers = Headers;
globalThis.Request = Request;
globalThis.Response = Response;
globalThis.fetch = fetch;
globalThis.crypto = crypto;
globalThis.Buffer = Buffer;

if (typeof globalThis.queueMicrotask !== 'function') {
  globalThis.queueMicrotask = function queueMicrotask(fn) {
    if (typeof fn !== 'function') {
      throw new TypeError('The "callback" argument must be of type Function');
    }
    Promise.resolve().then(fn);
  };
}

// Enhance `process.stdin` with Node.js-compatible EventEmitter streaming (`on('data')`,
// `on('end')`, `setEncoding`, `resume`, `Symbol.asyncIterator`) while preserving `.read()`.
if (globalThis.process && globalThis.process.stdin && typeof globalThis.process.stdin.on !== 'function') {
  const rawStdin = globalThis.process.stdin;
  const rawRead = typeof rawStdin.read === 'function' ? rawStdin.read.bind(rawStdin) : () => null;
  const emitter = new EventEmitter();
  let encoding = null;
  let scheduled = false;
  let ended = false;

  const scheduleDrain = () => {
    if (scheduled || ended) return;
    scheduled = true;
    globalThis.queueMicrotask(() => {
      if (ended) return;
      ended = true;
      const chunk = rawRead();
      if (chunk !== null && chunk !== undefined && chunk.length > 0) {
        const payload = encoding ? Buffer.from(chunk, 'utf8').toString(encoding) : Buffer.from(chunk, 'utf8');
        emitter.emit('data', payload);
      }
      emitter.emit('end');
    });
  };

  rawStdin.setEncoding = function setEncoding(enc) {
    encoding = enc ? String(enc) : 'utf8';
    return rawStdin;
  };
  rawStdin.resume = function resume() {
    scheduleDrain();
    return rawStdin;
  };
  rawStdin.pause = function pause() {
    return rawStdin;
  };
  rawStdin.on = function on(event, listener) {
    emitter.on(event, listener);
    if (event === 'data' || event === 'end') {
      scheduleDrain();
    }
    return rawStdin;
  };
  rawStdin.addListener = rawStdin.on;
  rawStdin.once = function once(event, listener) {
    emitter.once(event, listener);
    if (event === 'data' || event === 'end') {
      scheduleDrain();
    }
    return rawStdin;
  };
  rawStdin.off = function off(event, listener) {
    emitter.off(event, listener);
    return rawStdin;
  };
  rawStdin.removeListener = rawStdin.off;
  rawStdin.listeners = function listeners(event) {
    return emitter.listeners(event);
  };
  rawStdin[Symbol.asyncIterator] = async function* asyncIterator() {
    const chunk = rawRead();
    if (chunk !== null && chunk !== undefined && chunk.length > 0) {
      yield encoding ? Buffer.from(chunk, 'utf8').toString(encoding) : Buffer.from(chunk, 'utf8');
    }
  };
}

// Lazy-load axios on first global access so scripts that do not use axios pay zero parse cost.
let _cachedAxios;
function loadAxios() {
  if (!_cachedAxios) {
    _cachedAxios = globalThis.require('axios');
  }
  return _cachedAxios;
}

Object.defineProperty(globalThis, 'axios', {
  configurable: true,
  enumerable: true,
  get() {
    return loadAxios();
  },
  set(v) {
    Object.defineProperty(globalThis, 'axios', {
      value: v,
      writable: true,
      enumerable: true,
      configurable: true,
    });
  },
});

Object.defineProperty(globalThis, 'AxiosError', {
  configurable: true,
  enumerable: true,
  get() {
    return loadAxios().AxiosError;
  },
  set(v) {
    Object.defineProperty(globalThis, 'AxiosError', {
      value: v,
      writable: true,
      enumerable: true,
      configurable: true,
    });
  },
});
