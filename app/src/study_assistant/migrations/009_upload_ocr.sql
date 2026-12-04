-- OCR of uploads: which pages of an upload were read by OCR, and which OCR tool and version read them, so a
-- learner sees where each page's text came from and a change of the OCR tool can be traced to the uploads it read.

ALTER TABLE documents
    -- Numbers of the pages whose text came from OCR, in page order; empty when every page had a text layer. Set
    -- for every upload and for no course document, like the other upload columns.
    ADD COLUMN ocr_pages integer[],
    -- The OCR tool and its version, e.g. "ocrmypdf 17.14.2, tesseract 5.5.0", when OCR was run on some page
    -- (also when it read nothing there); NULL when every page had a text layer.
    ADD COLUMN ocr_engine text;

-- Uploads stored before OCR existed had no page read by it.
UPDATE documents SET ocr_pages = '{}' WHERE learner_id IS NOT NULL;

ALTER TABLE documents
    ADD CONSTRAINT documents_upload_ocr CHECK ((learner_id IS NULL) = (ocr_pages IS NULL));
