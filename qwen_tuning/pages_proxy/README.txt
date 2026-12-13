Qwen 自训练看板 · Cloudflare Pages 公网入口
==========================================

访问地址（已在用）
----------------
https://qwen-dashboard-6dm.pages.dev

链路：浏览器 -> *.pages.dev（Cloudflare 边缘）-> Pages Function 反代
      -> https://qwen.loadingvpn.cc.cd（命名隧道 qwen-dashboard）
      -> http://127.0.0.1:8090（web_dashboard.py，密码登录版）

为什么要这一层
--------------
本机宽带对 loadingvpn.cc.cd 做了 SNI 级 TLS RST，直接开
https://qwen.loadingvpn.cc.cd 在本机是 ERR_CONNECTION_RESET；
而 *.pages.dev 的 TLS 正常。所以用 Pages Function 中转，入口域名换成
pages.dev，源站仍然是那台机器上的 8090。

鉴权与加密（都在源站 8090 做，反代不改动任何逻辑）
------------------------------------------------
- 密码：PBKDF2-HMAC-SHA256，60 万次迭代，随机盐
- 会话 Cookie：HMAC-SHA256 签名，12 小时过期，HttpOnly + SameSite=Strict + Secure
- CSRF：双提交 Cookie，登录表单校验
- 登录限流：按 IP 计数 + 失败延迟
- 安全头：CSP、HSTS、X-Frame-Options: DENY、Referrer-Policy: no-referrer、
  Permissions-Policy、Cache-Control: no-store、X-Robots-Tag: noindex
- 传输：Cloudflare 边缘终止 TLS，回源走隧道 TLS

改密码：
  .\.venv\Scripts\python.exe -m qwen_tuning.web_dashboard --set-password

部署 / 更新
-----------
需要一个「Account > Cloudflare Pages > Edit」权限的 API Token
（控制台 profile/api-tokens 新建，名称 qwen-dashboard-pages）：

  $env:CF_API_TOKEN = 'cfut_xxx'
  .\qwen_tuning\pages_proxy\deploy_pages.ps1

脚本会自动建项目（direct upload）、上传 _worker.js、轮询到 deploy success。
改了 _worker.js 重跑一次即可，生产域名即时切换。

账号与项目
----------
account id: 753a3f84f2d94cef4ca1dcfc029bd5ac
project:    qwen-dashboard（生产分支 main）
生产域名:   qwen-dashboard-6dm.pages.dev

注意事项
--------
1. 用 curl 默认 UA 测会拿到 403（Cloudflare Bot Fight 的托管质询页），
   加浏览器 UA 就正常 200；真实浏览器不受影响。
2. Pages Function 是同 zone 反代，源站那一侧仍是完整鉴权流程，
   反代本身不持有任何凭据，也不缓存响应。
3. 想把入口换成自己的域名，需要一个新的 zone（当前 zone 被本机网络拦截），
   在 Pages 项目 -> 自定义域 里绑定即可。
4. Pages Functions 免费额度每天 10 万次请求；看板 2 秒轮询约 4.3 万次/天，单人够用。
