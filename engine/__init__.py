"""Verification engine: pure Python, no Django.

    wo_parser   Work order PDF  -> WorkOrderData (expected label text)
    pdf_text    Artwork PDF     -> label regions + text-layer lines
    imaging     region crops + OpenCV pre-processing for OCR
    ocr_client  OCR.space API wrapper
    cleaning    NLP text normalisation shared by both sides
    matcher     expected vs found -> MATCHED / WRONG / MISSING / ADDITIONAL
    pipeline    runs all of the above for one work order + artwork pair
"""
