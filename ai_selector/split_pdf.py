"""Split large PDF into smaller chunks under 200MB."""
import fitz, os

pdf_path = os.path.join(os.path.dirname(__file__), 'references', 'z哥直播总结.pdf')
out_dir = os.path.join(os.path.dirname(__file__), 'references', 'split')

doc = fitz.open(pdf_path)
total = doc.page_count
half = total // 2

os.makedirs(out_dir, exist_ok=True)

for part, (start, end) in enumerate([(0, half), (half, total)], 1):
    new_doc = fitz.open()
    for i in range(start, end):
        new_doc.insert_pdf(doc, from_page=i, to_page=i)
    out_path = os.path.join(out_dir, f'z哥直播总结_part{part}.pdf')
    new_doc.save(out_path)
    new_doc.close()
    size = os.path.getsize(out_path) / 1024 / 1024
    print(f'Part {part}: pages {start+1}-{end} -> {out_path} ({size:.0f} MB)')

doc.close()
print('Done')
