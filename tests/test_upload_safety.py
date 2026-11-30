import asyncio
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
import api


class Upload:
    filename = 'existing.pdf'

    async def read(self, size):
        assert size == 10 * 1024 * 1024 + 1
        return b'%PDF-1.5\nexisting'


def test_upload_does_not_overwrite_existing_document(tmp_path, monkeypatch):
    target = tmp_path / 'existing.pdf'
    target.write_bytes(b'original')
    monkeypatch.setattr(api, 'DATA_DIR', tmp_path)
    invalidate = Mock()
    monkeypatch.setattr(api, 'invalidate_bm25_cache', invalidate)
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.upload_pdf(Upload()))
    assert error.value.status_code == 409
    assert target.read_bytes() == b'original'
    invalidate.assert_not_called()


def test_empty_reindex_preserves_cache(monkeypatch):
    monkeypatch.setattr(api, 'load_all_documents', lambda _: [])
    invalidate = Mock()
    monkeypatch.setattr(api, 'invalidate_bm25_cache', invalidate)
    with pytest.raises(HTTPException) as error:
        api.reindex_guidelines()
    assert error.value.status_code == 404
    invalidate.assert_not_called()
