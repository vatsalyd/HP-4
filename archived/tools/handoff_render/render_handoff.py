"""Render the five explicitly separated Markdown pages to printable HTML.

Standard library only. PDF printing/visual verification is a separate step.
"""
import html
import re
from pathlib import Path

ROOT=Path('D:/projects/HP-4/week1_baseline_handoff')


def inline(text):
    pattern=r'`[^`]+`|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*'
    output=[]; cursor=0
    for token in re.finditer(pattern,text):
        output.append(html.escape(text[cursor:token.start()]))
        value=token.group()
        if value.startswith('`'):
            output.append('<code>'+html.escape(value[1:-1])+'</code>')
        elif value.startswith('**'):
            output.append('<strong>'+html.escape(value[2:-2])+'</strong>')
        else:
            link=re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)',value)
            output.append('<a href="'+html.escape(link[2],quote=True)+'">'+html.escape(link[1])+'</a>')
        cursor=token.end()
    output.append(html.escape(text[cursor:]))
    return ''.join(output)


def block(source):
    lines=[line for line in source.strip().splitlines() if not line.startswith('<div ')]
    rendered=[]; index=0
    while index<len(lines):
        line=lines[index].strip()
        if not line:
            index+=1; continue
        if line.startswith('#'):
            match=re.match(r'^(#{1,3}) (.+)$',line)
            if not match: raise ValueError('Unsupported heading')
            level=len(match[1]);rendered.append(f'<h{level}>'+inline(match[2])+f'</h{level}>');index+=1
        elif line.startswith('|'):
            rows=[]
            while index<len(lines) and lines[index].strip().startswith('|'):
                row=[cell.strip() for cell in lines[index].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',cell) for cell in row): rows.append(row)
                index+=1
            table='<table><thead><tr>'+''.join('<th>'+inline(cell)+'</th>' for cell in rows[0])+'</tr></thead><tbody>'
            for row in rows[1:]:table+='<tr>'+''.join('<td>'+inline(cell)+'</td>' for cell in row)+'</tr>'
            rendered.append(table+'</tbody></table>')
        else:
            paragraph=[line];index+=1
            while index<len(lines) and lines[index].strip() and not lines[index].startswith(('#','|','<div ')):
                paragraph.append(lines[index].strip());index+=1
            rendered.append('<p>'+inline(' '.join(paragraph))+'</p>')
    return '\n'.join(rendered)


def main():
    markdown=(ROOT/'Baselines.md').read_text(encoding='utf-8')
    pages=markdown.split('<!-- PAGE BREAK -->')
    if len(pages)!=5:raise ValueError(f'Expected five pages, got {len(pages)}')
    if 'PENDING_' in markdown:raise ValueError('Assemble the evidence before rendering placeholders')
    css='''
@page{size:A4;margin:0}
*{box-sizing:border-box}html,body{margin:0;padding:0;color:#142c43;background:#e5ebf1}
body{font-family:Arial,"Segoe UI",sans-serif;font-size:10.1pt;line-height:1.32}
.page{width:210mm;height:297mm;padding:13mm 15mm 10mm;background:white;margin:0 auto 10mm;display:flex;flex-direction:column;break-after:page;page-break-after:always}
.page:last-child{break-after:auto;page-break-after:auto}
.running{font-size:8.1pt;letter-spacing:1.1px;font-weight:700;color:#257d84;border-bottom:2pt solid #173a54;padding:0 0 6pt;margin:0 0 10pt;flex:none}
.content{flex:1;min-height:0}
h1{font-size:23pt;line-height:1.08;letter-spacing:-.5px;margin:0 0 11pt;color:#12334b}
h2{font-size:12pt;line-height:1.2;margin:11pt 0 5.5pt;color:#173a54}
h3{font-size:10.9pt;line-height:1.2;margin:11pt 0 5pt;color:#20767d}
p{margin:0 0 7pt}strong{font-weight:700}a{color:#195d80;text-decoration:none;overflow-wrap:anywhere}
code{font:8.1pt Consolas,"Courier New",monospace;overflow-wrap:anywhere;word-break:break-word;color:#263f56}
table{width:100%;border-collapse:collapse;margin:6pt 0 9pt;table-layout:auto;font-size:9.0pt;line-height:1.24}
th{text-align:left;background:#173a54;color:white;font-weight:700;padding:6pt 6pt;border:1px solid #173a54}
td{vertical-align:top;padding:5.2pt 6pt;border-bottom:1px solid #cdd8e2}tr:nth-child(even) td{background:#f3f7fa}
td code{font-size:7.9pt}th,td{overflow-wrap:anywhere}
.page1{font-size:10.6pt;line-height:1.38}.page1 h1{font-size:27pt;margin-bottom:10pt}.page1 table{font-size:11pt;margin-bottom:14pt}
.page2{font-size:9.7pt;line-height:1.27}.page2 h1{font-size:21pt}.page2 table{font-size:8.8pt}.page2 td{padding:4.8pt 6pt}
.page3{font-size:9.4pt;line-height:1.28}.page3 table:first-of-type{font-size:8.5pt}.page3 table:first-of-type td{padding:4.7pt 5pt}.page3 code{font-size:7.6pt}
.page3 table:first-of-type th:nth-child(1){width:19%}.page3 table:first-of-type th:nth-child(2){width:38%}.page3 table:first-of-type th:nth-child(3){width:43%}
.page4{font-size:9.2pt;line-height:1.25}.page4 h1{font-size:21pt}.page4 h2{margin:9pt 0 5pt}.page4 table{font-size:8.7pt;line-height:1.2}.page4 td{padding:4.4pt 6pt}
.page5{font-size:9.7pt;line-height:1.27}.page5 table:first-of-type{font-size:8.8pt}.page5 table:last-of-type{font-size:8.5pt}
.footer{flex:none;border-top:1px solid #bdcdd8;padding-top:6pt;margin-top:9pt;display:flex;justify-content:space-between;font-size:7.5pt;color:#607588;line-height:1.2}
@media print{html,body{background:white}.page{margin:0}}
'''
    document='<!doctype html><html><head><meta charset="utf-8"><title>IIT_9984 - Week 1 baselines</title><style>'+css+'</style></head><body>'
    for number,page in enumerate(pages,1):
        document+=f'<section class="page page{number}"><header class="running">IIT_9984 / RIME / TRACK 1 / WEEK 1</header><main class="content">'+block(page)+'</main><footer class="footer"><span>Lead Part 3 / Maithili</span><span>Git revisions identify repository pins; SHA-256 identifies files.</span><span>'+str(number)+' / 5</span></footer></section>'
    document+='''<script>document.documentElement.dataset.layoutQa=JSON.stringify(Array.from(document.querySelectorAll('.content')).map((e,i)=>({page:i+1,clientHeight:e.clientHeight,scrollHeight:e.scrollHeight,overflow:e.scrollHeight>e.clientHeight+1})));</script></body></html>'''
    (Path(__file__).resolve().parent/'Baselines.html').write_text(document,encoding='utf-8')
    print('Rendered five sections to', Path(__file__).resolve().parent/'Baselines.html')


if __name__=='__main__':main()
