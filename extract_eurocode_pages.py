import pdfplumber
import os

# Define source and destination directories as relative paths
source_dir = "data/eurocode_pdfs"
output_dir = "data/eurocodes"

# Page ranges to extract for EN 1992-1-1
page_ranges = {
    "EN_1992-1-1.pdf": [
        48, 54,  # Durability and Cover (pages 49-54, 0-based: 48-53)
        84, 116,  # Ultimate Limit States (pages 85-117, 0-based: 84-116)
        119, 129  # Serviceability Limit States (pages 120-130, 0-based: 119-129)
    ],
"EN_1993_1_1.pdf": [
        0, 86
    ]

}

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Process each PDF
for pdf_file, pages in page_ranges.items():
    full_path = os.path.join(source_dir, pdf_file)
    output_file = os.path.join(output_dir, f"{os.path.splitext(pdf_file)[0]}.txt")

    # Debug: Check if file exists
    if not os.path.exists(full_path):
        print(f"File not found: {full_path}")
        continue

    with pdfplumber.open(full_path) as pdf:
        # Extract specified pages
        text = ""
        for i in range(0, len(pages), 2):
            start = pages[i]  # 0-based index
            end = pages[i + 1] if i + 1 < len(pages) else start + 1
            for page in pdf.pages[start:end]:
                text += page.extract_text() or ""
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(text)
    print(f"Extracted pages from {pdf_file} to {output_file}")

print("Extraction complete!")