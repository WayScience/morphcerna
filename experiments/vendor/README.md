# Vendored scripts

`plotly-gl3d.min.js` is Plotly.js 4.3.1, the `gl3d` build (3D scatter and
surface charts only). It is MIT licensed (see `PLOTLY-LICENSE`) and the file keeps
its own licence header. The report inlines it so the page works offline.

- Source: npm package `plotly.js-gl3d-dist-min` 4.3.1.
- npm integrity: `sha512-UPrpFpeL1PDXLAerd6KnxFcNeoSi8zE2Xk8Rp7BeGTOWj4VHsQQYrmNsVYYiuC944DFiBZv6Oq/ER3PcCIzuCQ==`
- SHA-256 of `plotly-gl3d.min.js`: `ca730fb506d63d69b6fa20dbe0188969ac526a8f5cee25891bcd4c1b505cc2b7`

`tests/test_full_results.py` checks the hash. To update it, download the new
package, replace the file, and change the version and both hashes here and in the
test.
