// Cloudflare Pages Function: reverse proxy for the Qwen self-training dashboard.
// Deployed as `_worker.js` at the Pages project root (Advanced mode).
// Purpose: serve the password-protected dashboard through *.pages.dev, which is
// reachable from networks that reset TLS to the loadingvpn.cc.cd zone.

const ORIGIN = "https://qwen.loadingvpn.cc.cd";

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const target = new URL(url.pathname + url.search, ORIGIN);

    const headers = new Headers(request.headers);
    headers.set("Host", target.host);
    headers.set("X-Forwarded-Host", url.host);
    headers.set("X-Forwarded-Proto", "https");
    const clientIp = request.headers.get("CF-Connecting-IP");
    headers.delete("cf-connecting-ip");
    headers.delete("cf-ray");
    headers.delete("cf-visitor");
    if (clientIp) {
      headers.set("CF-Connecting-IP", clientIp);
      headers.set("X-Forwarded-For", clientIp);
    }

    const init = {
      method: request.method,
      headers,
      redirect: "manual",
    };
    if (request.method !== "GET" && request.method !== "HEAD") {
      init.body = await request.arrayBuffer();
    }

    let upstream;
    try {
      upstream = await fetch(target.toString(), init);
    } catch (err) {
      return new Response("upstream unreachable: " + String(err), {
        status: 502,
        headers: {
          "content-type": "text/plain; charset=utf-8",
          "cache-control": "no-store",
        },
      });
    }

    const outHeaders = new Headers(upstream.headers);
    for (const h of [
      "content-encoding",
      "content-length",
      "transfer-encoding",
      "connection",
    ]) {
      outHeaders.delete(h);
    }
    outHeaders.set("X-Proxy-By", "cf-pages-qwen");

    return new Response(upstream.body, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers: outHeaders,
    });
  },
};
