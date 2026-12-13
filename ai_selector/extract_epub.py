"""Extract text from epub books."""
import ebooklib, os, sys
from ebooklib import epub
from bs4 import BeautifulSoup

ref = os.path.join(os.path.dirname(__file__), 'references')

books = [
    '股票魔法师4：赢家法则.epub',
    '股票魔法师2：像冠军一样思考和交易.epub',
    '股票魔法师1：纵横天下股市的奥秘 .epub',
]

for fname in books:
    path = os.path.join(ref, fname)
    if not os.path.exists(path):
        print(f'  MISSING: {fname}')
        continue
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f'Processing: {fname} ({size_mb:.0f}MB)...')
    try:
        book = epub.read_epub(path)
        all_text = []
        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                soup = BeautifulSoup(item.get_content(), 'html.parser')
                text = soup.get_text().strip()
                if text:
                    all_text.append(text)
        content = '\n\n'.join(all_text)
        out_name = fname.replace('.epub', '.txt')
        with open(os.path.join(ref, out_name), 'w', encoding='utf-8') as f:
            f.write(content)
        print(f'  DONE: {len(content)} chars -> {out_name}')
    except Exception as e:
        print(f'  ERROR: {type(e).__name__}: {e}')
