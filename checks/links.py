"""可选的联网审校。只对教材已列出的公开 HTTPS 引用进行小规模顺序请求。"""
from pathlib import Path
from urllib.parse import urlsplit,urldefrag
import subprocess
import time
import sys

def check(url, head=True):
    flags=['--head'] if head else ['--range','0-4095']
    result=subprocess.run(['curl','--location','--max-redirs','6','--proto','=https','--proto-redir','=https',
        '--silent','--show-error','--connect-timeout','6','--max-time','16','--output',
        'NUL' if sys.platform=='win32' else '/dev/null','--write-out','%{http_code}',*flags,url],
        capture_output=True,text=True)
    return result.stdout.strip() if not result.returncode else 'curl '+str(result.returncode)


def main():
    urls=sorted({urldefrag(url)[0] for url in Path('.generated/references.txt').read_text().splitlines()})
    last=0.
    bad=0
    for url in urls:
        p=urlsplit(url)
        if p.scheme!='https' or p.username or p.password or p.hostname in ('localhost','127.0.0.1'):
            raise ValueError("请审查非公开链接")
        if p.hostname=='arxiv.org':
            time.sleep(max(0.,last+3.2-time.monotonic()))
            last=time.monotonic()
        status=check(url)
        if status not in ('200','206','429') and p.hostname!='arxiv.org':
            status=check(url,False)
        if status not in ('200','206'):
            bad+=1
        print(status,url,flush=True)
    print("已请求",len(urls),"个去掉片段标识后的地址，需复查",bad,"个响应。")
    if bad:
        raise SystemExit(1)


if __name__=="__main__":
    main()
