#!/usr/bin/env python3
"""Extract all reference docx/PDF into a single text file."""
import os, sys

ref_dir = os.path.join(os.path.dirname(__file__), 'references')
out_file = os.path.join(ref_dir, 'reference_text.txt')

all_parts = []

for fname in sorted(os.listdir(ref_dir)):
    path = os.path.join(ref_dir, fname)
    if not os.path.isfile(path):
        continue
    basename = os.path.basename(path)
    size_mb = os.path.getsize(path) / 1024 / 1024

    try:
        if fname.endswith('.docx'):
            from docx import Document
            doc = Document(path)
            lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            content = '\n'.join(lines)
            print(f'  DOCX: {basename} -> {len(content)} chars')

        elif fname.endswith('.pdf'):
            if size_mb > 50:
                print(f'  SKIP: {basename} ({size_mb:.0f} MB, too large)')
                continue
            import fitz
            doc = fitz.open(path)
            pages = []
            for page in doc:
                t = page.get_text()
                if t.strip():
                    pages.append(t.strip())
            doc.close()
            content = '\n'.join(pages)
            print(f'  PDF: {basename} -> {len(content)} chars')
        else:
            continue

        all_parts.append(f'===== {basename} =====\n{content}\n\n')

    except Exception as e:
        print(f'  ERROR: {basename}: {e}')

merged = '\n'.join(all_parts)
with open(out_file, 'w', encoding='utf-8') as f:
    f.write(merged)
print(f'\nDone: {len(merged)} chars -> {out_file}')
