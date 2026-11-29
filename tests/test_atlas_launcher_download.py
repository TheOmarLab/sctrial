"""The launcher streams each authenticated export once and releases its HDF5 overlay."""

import json
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import h5py
import pytest
import test_interactive_atlas as atlas

from sctrial.interactive._export import PendingDownloads, StudyDownload

public_h5ad = atlas.public_h5ad


def export_pages(study, output):
    page = 64 * 1024
    size = output.stat().st_size
    body = bytearray(struct.pack(">8sQQ", b"SCTGSEA1", size, min(size, study.stat().st_size)))
    with study.open("rb") as a, output.open("rb") as b:
        for offset in range(0, size, page):
            data = b.read(page)
            if a.read(page) != data:
                body.extend(struct.pack(">QI", offset, len(data)))
                body.extend(data)
    return bytes(body)


def test_launcher_attachment_authorization_and_concurrent_downloads(public_h5ad, tmp_path):
    source, _ = public_h5ad
    outputs = []
    for key in ["accession", "source_accession"]:
        path = tmp_path / (key + ".h5ad")
        shutil.copyfile(source, path)
        with h5py.File(path, "r+") as h5ad:
            h5ad["uns"].attrs[key] = "GSE169246"
        outputs.append(path)

    launcher_study = tmp_path / "study.h5ad"
    shutil.copyfile(source, launcher_study)
    with atlas.serve(launcher_study) as (server, _):
        prepare = server.origin + "/local/h5ad/export"
        headers = {
            "Origin": server.origin,
            "Content-Type": "application/octet-stream",
            "X-sctrial-session": server.session,
        }

        def request(url, body=None, outgoing=None):
            opener = build_opener(ProxyHandler({}))
            with opener.open(Request(url, data=body, headers=outgoing or {}), timeout=15) as r:
                return r.read()

        payloads = [export_pages(source, path) for path in outputs]
        for changes in [
            {"Origin": "https://example.org"},
            {"X-sctrial-session": ""},
            {"Host": "example.org"},
        ]:
            with pytest.raises(HTTPError) as denied:
                request(prepare, payloads[0], {**headers, **changes})
            assert denied.value.code == 403

        with pytest.raises(HTTPError) as invalid:
            request(prepare, payloads[0][:-1], headers)
        assert invalid.value.code == 400

        def register(body):
            return server.origin + json.loads(request(prepare, body, headers))["url"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            urls = list(pool.map(register, payloads))
            assert len(set(urls)) == 2
            with pytest.raises(HTTPError) as denied:
                request(urls[0], outgoing={"Host": "example.org"})
            assert denied.value.code == 403
            copies = list(pool.map(request, urls))

        assert copies == [path.read_bytes() for path in outputs]
        for url in urls:
            with pytest.raises(HTTPError) as consumed:
                request(url)
            assert consumed.value.code == 404

        stale_url = register(payloads[0])
        stat = launcher_study.stat()
        os.utime(launcher_study, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        with pytest.raises(HTTPError) as changed:
            request(stale_url)
        assert changed.value.code == 409
        with pytest.raises(HTTPError) as stale:
            register(payloads[1])
        assert stale.value.code == 409


def test_unclaimed_attachments_release_the_temporary_files():
    store = PendingDownloads()
    header = struct.pack(">8sQQ", b"SCTGSEA1", 1, 1)
    items = [StudyDownload.read(BytesIO(header), len(header), 1) for _ in range(2)]
    expired, unclaimed = (store.add(item) for item in items)
    store._discard(expired)
    assert store.take(expired) is None
    assert items[0].patches.closed
    store.close()
    assert store.take(unclaimed) is None
    assert items[1].patches.closed
