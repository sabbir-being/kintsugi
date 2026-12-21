"""Pull one file out of a large zip on the web without downloading the whole zip.

It reads the zip's table of contents from the end of the file with HTTP range
requests, then fetches only the bytes of the file it needs.
"""
import struct
import sys
import urllib.request
import zlib


def _get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "kintsugi-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError("The server didn't accept a partial download.")
        return r.read()


def _size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "kintsugi-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def list_members(url):
    size = _size(url)
    tail = _get(url, max(0, size - 65536 - 22), size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("Not a zip file.")
    cd_size, cd_offset = struct.unpack("<II", tail[eocd + 12:eocd + 20])
    if cd_offset == 0xFFFFFFFF:  # zip64
        loc = tail.rfind(b"PK\x06\x07")
        (z64_eocd,) = struct.unpack("<Q", tail[loc + 8:loc + 16])
        rec = _get(url, z64_eocd, z64_eocd + 55)
        cd_size, cd_offset = struct.unpack("<QQ", rec[40:56])
    cd = _get(url, cd_offset, cd_offset + cd_size - 1)
    members, p = {}, 0
    while cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        (offset,) = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):  # zip64 sizes and offset
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = extra[q + 4:q + 4 + hlen]
                k = 0
                if usize == 0xFFFFFFFF:
                    (usize,) = struct.unpack("<Q", vals[k:k + 8]); k += 8
                if csize == 0xFFFFFFFF:
                    (csize,) = struct.unpack("<Q", vals[k:k + 8]); k += 8
                if offset == 0xFFFFFFFF:
                    (offset,) = struct.unpack("<Q", vals[k:k + 8]); k += 8
            q += 4 + hlen
        members[name] = (offset, csize, usize, method)
        p += 46 + nlen + elen + clen
    return members


def extract(url, member, out_path):
    offset, csize, usize, method = list_members(url)[member]
    head = _get(url, offset, offset + 29)
    nlen, elen = struct.unpack("<HH", head[26:30])
    start = offset + 30 + nlen + elen
    data = _get(url, start, start + csize - 1)
    if method == 8:
        data = zlib.decompress(data, -15)
    elif method != 0:
        raise RuntimeError(f"Unsupported compression method {method}.")
    if len(data) != usize:
        raise RuntimeError("The extracted file has the wrong size.")
    with open(out_path, "wb") as f:
        f.write(data)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        for name, (_o, c, u, _m) in list_members(sys.argv[1]).items():
            print(f"{u:>12} {name}")
    else:
        extract(sys.argv[1], sys.argv[2], sys.argv[3])
