#!/usr/bin/env python3
"""Minimal dependency-free Markdown -> styled HTML report converter."""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

CSS = """
:root{--bg:#ffffff;--fg:#1f2937;--muted:#6b7280;--border:#e5e7eb;--soft:#f8fafc;--blue:#1d4ed8;--blue-soft:#eff6ff;--warn:#b45309;--warn-bg:#fffbeb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.75 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.layout{display:flex;max-width:1440px;margin:0 auto}
nav{width:250px;flex:none;position:sticky;top:0;height:100vh;overflow:auto;padding:28px 18px;border-right:1px solid var(--border);background:var(--soft)}
nav .title{font-weight:600;font-size:15px;margin-bottom:18px;color:var(--blue)}
nav a{display:block;color:var(--muted);text-decoration:none;font-size:13px;padding:4px 8px;border-radius:6px;line-height:1.4}
nav a:hover{background:var(--blue-soft);color:var(--blue)}
nav a.lvl3{padding-left:20px;font-size:12px}
main{flex:1;min-width:0;padding:36px 56px 80px}
h1,h2,h3,h4{font-weight:600;line-height:1.35;margin:1.6em 0 .6em}
h1{font-size:28px;margin-top:0;padding-bottom:14px;border-bottom:2px solid var(--blue)}
h2{font-size:20px;padding-bottom:8px;border-bottom:1px solid var(--border)}
h3{font-size:16px}
p{margin:.7em 0}
ul,ol{margin:.6em 0 .6em 1.4em;padding:0}
li{margin:.25em 0}
code{background:var(--soft);border:1px solid var(--border);padding:1px 5px;border-radius:4px;font:13px/1.5 "SFMono-Regular",Consolas,monospace}
pre{background:#0f172a;color:#e2e8f0;padding:16px 18px;border-radius:8px;overflow-x:auto;font:13px/1.6 "SFMono-Regular",Consolas,monospace}
pre code{background:none;border:none;color:inherit;padding:0}
table{border-collapse:collapse;width:100%;margin:1em 0;font-size:14px}
th,td{border:1px solid var(--border);padding:8px 11px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}
tr:nth-child(even) td{background:#fcfdff}
blockquote{margin:1em 0;padding:10px 16px;border-left:3px solid var(--warn);background:var(--warn-bg);color:#78350f;border-radius:0 6px 6px 0}
blockquote p{margin:.3em 0}
hr{border:none;border-top:1px solid var(--border);margin:2em 0}
a{color:var(--blue)}
@media(max-width:960px){nav{display:none}main{padding:24px 20px}}
@media print{nav{display:none}main{padding:0}}
"""


def inline(text: str) -> str:
    out = html.escape(text)
    out = re.sub(r'`([^`]+)`', r'<code>\1</code>', out)
    out = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', out)
    out = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', out)
    out = re.sub(r'\[([^\]]+)\]\(([^)]+)\)',
                 r'<a href="\2" target="_blank" rel="noopener">\1</a>', out)
    return out


def convert(md: str) -> tuple[str, str]:
    lines = md.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    i = 0
    slug_count: dict[str, int] = {}

    def slug(title: str) -> str:
        base = re.sub(r'[^\w\u4e00-\u9fff]+', '-', title.lower()).strip('-') or 'sec'
        slug_count[base] = slug_count.get(base, 0) + 1
        return base if slug_count[base] == 1 else f'{base}-{slug_count[base]}'

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith('```'):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            i += 1
            out.append(f'<pre><code class="lang-{html.escape(lang)}">'
                       + html.escape('\n'.join(code_lines)) + '</code></pre>')
            continue

        if not stripped:
            i += 1
            continue

        if stripped.startswith('---') and set(stripped) == {'-'}:
            out.append('<hr>')
            i += 1
            continue

        m = re.match(r'^(#{1,4})\s+(.*)$', stripped)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            sid = slug(title)
            if level in (2, 3):
                toc.append((level, sid, title))
            out.append(f'<h{level} id="{sid}">{inline(title)}</h{level}>')
            i += 1
            continue

        if stripped.startswith('>'):
            quote = []
            while i < len(lines) and lines[i].strip().startswith('>'):
                quote.append(lines[i].strip().lstrip('>').strip())
                i += 1
            out.append('<blockquote>' + ' '.join(inline(q) for q in quote) + '</blockquote>')
            continue

        if stripped.startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s:\-|]+\|$', lines[i + 1].strip()):
            def cells(row: str) -> list[str]:
                return [c.strip() for c in row.strip().strip('|').split('|')]

            headers = cells(stripped)
            i += 2
            body = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                body.append(cells(lines[i]))
                i += 1
            thead = '<thead><tr>' + ''.join(f'<th>{inline(c)}</th>' for c in headers) + '</tr></thead>'
            tbody = '<tbody>' + ''.join(
                '<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in row) + '</tr>'
                for row in body) + '</tbody>'
            out.append(f'<table>{thead}{tbody}</table>')
            continue

        if re.match(r'^(\s*)([-*]|\d+\.)\s+', line):
            ordered = bool(re.match(r'^\s*\d+\.\s+', line))
            tag = 'ol' if ordered else 'ul'
            items = []
            while i < len(lines) and re.match(r'^\s*([-*]|\d+\.)\s+', lines[i]):
                item = re.sub(r'^\s*(?:[-*]|\d+\.)\s+', '', lines[i])
                items.append(f'<li>{inline(item.strip())}</li>')
                i += 1
            out.append(f'<{tag}>' + ''.join(items) + f'</{tag}>')
            continue

        para = []
        while (i < len(lines) and lines[i].strip()
               and not lines[i].strip().startswith(('#', '>', '|', '```', '---'))
               and not re.match(r'^\s*([-*]|\d+\.)\s+', lines[i])):
            para.append(lines[i].strip())
            i += 1
        out.append('<p>' + inline(' '.join(para)) + '</p>')

    nav = '<div class="title">目录 · DESIGN</div>' + ''.join(
        f'<a class="lvl{level}" href="#{sid}">{html.escape(title)}</a>'
        for level, sid, title in toc)
    return nav, '\n'.join(out)


def main() -> None:
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    nav, body = convert(src.read_text(encoding='utf-8'))
    doc = (f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>双臂抓取控制系统 — 校招项目设计方案</title><style>{CSS}</style></head>'
           f'<body><div class="layout"><nav>{nav}</nav><main>{body}</main></div></body></html>')
    dst.write_text(doc, encoding='utf-8')
    print(f'generated {dst} ({len(doc)} chars)')


if __name__ == '__main__':
    main()
