# FWSP 学术 Blog

面向机器学习课堂的论文导读。 [在线阅读](https://peterapans.github.io/fwsp-paper-blog/) · [论文预印本 v1](https://arxiv.org/abs/2611.34612v1)

## 编辑和预览

1. 克隆 [仓库](https://github.com/peterapans/fwsp-paper-blog)，阅读 [AGENTS.md](AGENTS.md)，从 `main` 创建工作分支。
2. 在 [docs/article.md](docs/article.md) 编辑正文、图表标记和公式。版式和交互逻辑在 [build.py](build.py)。由构建脚本生成 `docs/index.html`。
3. 使用 Python 3.12 或兼容版本构建并预览。建议先创建并激活本地虚拟环境。

   ```bash
   python -m pip install -r requirements.txt
   python build.py
   python -m http.server 8000 --bind 127.0.0.1 --directory docs
   ```

4. 打开 `http://127.0.0.1:8000/`。检查目录跳转、行内及独立公式、桌面及窄屏排版。投影实验将 α 调到 1 时应显示 `(3, 0.00)`。Fisher 实验点击「使用闭式最优方向」后应显示 `6.34°` 和 `4.444`。进入并退出「课堂展示模式」，确认目录显隐和字号变化。
5. 将源文件和生成的 HTML 提交到同一次改动，通过 PR 合入 `main`。GitHub Actions 会重新构建，检查提交的 HTML 是否与源文件一致。

也可直接打开 `docs/index.html`。公式渲染需要浏览器能够访问 MathJax CDN，课堂实验在浏览器本地运行。

## 部署与协作

GitHub Pages 从 `main` 分支的 `/docs` 发布。每次合并后检查仓库的 Pages 部署状态，再打开线上页面确认变更。`.nojekyll` 让 Pages 直接发布构建好的静态文件。

已有写权限的协作者或 Agent 可使用 Git 或获授权的 GitHub 连接器提交分支。只支持网页编辑的 Agent 可以先提交 Markdown 改动，由同一分支上的协作者运行构建并提交 HTML。核对论文结论和实验引用时使用 [arXiv v1 原文 PDF](https://arxiv.org/pdf/2611.34612v1)。
