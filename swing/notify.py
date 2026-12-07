"""Discord への通知（Webhook）。2000文字制限があるので行ごとに分けて送る"""
import os
import sys
import time
import requests


def _post(url, chunk):
    err = ''
    for _ in range(5):
        try:
            r = requests.post(url, params={'wait': 'true'}, json={'content': chunk}, timeout=30)
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:150]}"
            time.sleep(3)
            continue
        if r.ok:
            return ''
        err = f"HTTP {r.status_code} {r.text[:200]}"
        if r.status_code == 429:
            try:
                time.sleep(float(r.json().get('retry_after', 2)) + 0.5)
            except Exception:
                time.sleep(3)
        elif r.status_code >= 500:
            time.sleep(3)
        else:
            break
    return err


def send(content):
    print(content)
    url = os.environ.get('DISCORD_WEBHOOK_URL', '').strip()
    if not url:
        print("::warning::DISCORD_WEBHOOK_URL が未設定のため通知は送りません")
        return False
    chunks, chunk = [], ''
    for ln in content.split('\n'):
        if len(chunk) + len(ln) + 1 > 1900:
            chunks.append(chunk)
            chunk = ''
        chunk += ln + '\n'
    if chunk.strip():
        chunks.append(chunk)
    errors = [e for i, ch in enumerate(chunks) if (i == 0 or time.sleep(1) is None) and (e := _post(url, ch))]
    if errors:
        print(f"::error::Discordへの送信に失敗: {errors[0]}")
        sys.exit(1)
    return True
