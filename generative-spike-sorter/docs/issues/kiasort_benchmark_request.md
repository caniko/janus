# Benchmark Request (Pre-v1.0 Blocker): Run Official KIASORT (MATLAB) on 16 Paired Biological Recordings (DANDI 000618)

[caniko/janus#1](https://github.com/caniko/janus/issues/1) · `help wanted`

---

Janus v1.0 is blocked until we can score **official KIASORT** on the same voltage as Production, seeded Lupin, MountainSort5 and Kilosort4. Our Linux development host has no MATLAB. The published simulation plot does not provide comparable per-recording F1. We'll score locally at 0.2 ms and report 0.5 ms on the same mapping.

**ADR-33 Path B is approved for two fresh runs on the opened 16.** The [contributor's report](https://github.com/caniko/janus/issues/1#issuecomment-7803524350) confirms the default failure on R2024b. R2022b stops even earlier because `median` rejects `'omitmissing'`. This kit requires **MATLAB R2024b or newer**. [KIASORT #3](https://github.com/banaiek/KIASORT/issues/3) is open. This is a Janus comparison profile, not an upstream default or a fix endorsed by the authors.

At [the pinned revision](https://github.com/banaiek/KIASORT/tree/5df7aa089a72d5d83049d316ee6ddaca516893e9), [300](https://github.com/banaiek/KIASORT/blob/5df7aa089a72d5d83049d316ee6ddaca516893e9/kiaSort_main_configs.m#L16) [one-second chunks](https://github.com/banaiek/KIASORT/blob/5df7aa089a72d5d83049d316ee6ddaca516893e9/kiaSort_extended_configs.m#L7) need at least 300 s. `m57` and `m14` are shorter even in full. On 30 s [line 149](https://github.com/banaiek/KIASORT/blob/5df7aa089a72d5d83049d316ee6ddaca516893e9/kiaSort_main_extract_sample_data.m#L149) calls `randi(3000-30000+1)`. Our `adr33_30_chunks` profile sets `numSampleChunks=30` for everyone, giving `randi(1)`. That's the only algorithm override. No padding, tiling, longer slices, per-recording tuning, curation or edits to KIASORT. No old diagnostic outputs. Leave the issue open until we verify the comparison.

## Opened inputs only

[DANDI 000618](https://dandiarchive.org/dandiset/000618/draft), first 900,000 frames. Hash little-endian signed int16, frame-major in original channel order, without headers or scaling. Never open `/units`, reference traces or spike times. The fetcher reads only the extracellular slice and electrode x/y/z (plus HDF5 metadata). **Sealed v6 stays frozen. Do not seek, fetch or stage it.**

|Key|Asset ID|NWB path|Input|source_sha256|
|---|---|---|---|---|
|m108|`6864d7f3-08cf-4ae9-bf47-bf29048b7f7b`|`sub-paired-english/sub-paired-english_ses-paired-english-m108-191125-163508_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`92a6334379aed38c208f6f18fbf9cae1fa5e05767e3d2043dc7e8362effee88d`|
|m57|`172f686e-2352-452f-9677-bd6d84b5fd4e`|`sub-paired-english/sub-paired-english_ses-paired-english-m57-191105-141906_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`804860783ea1aa29bceec00320a95fa56997bb6dbdf7e73627efaed9dfad4967`|
|m14|`d640df3f-a20f-4a2e-96d3-7e439273bc5d`|`sub-paired-english/sub-paired-english_ses-paired-english-m14-190326-155432_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`2f82a07f75b683a31ca69cd638400154d2217f6e3fc988c63949b22229520775`|
|m113|`e5844f6e-b5cb-4dd0-8082-89daead209de`|`sub-paired-english/sub-paired-english_ses-paired-english-m113-191125-204935_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`c9cdae315e1ac909c0abc6c05c9c5f86f9ddf97909dd680d972b92f946316687`|
|m139|`24a55043-6f2b-4807-b13c-3285bfb07d9e`|`sub-paired-english/sub-paired-english_ses-paired-english-m139-200114-195433_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`8d6e9c1d9c22367b3180b230d547fe498cdce2f619a9de0a238446a140767c49`|
|m15|`7006db34-eb02-4453-b747-97ec1d3c4018`|`sub-paired-english/sub-paired-english_ses-paired-english-m15-190315-145422_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`8893f7f5538068592cf33ab6c260047ceb551b84234028789d8661cc5e80be18`|
|m52|`2df38d6e-2ef8-43f4-b2ea-0afa584e107e`|`sub-paired-english/sub-paired-english_ses-paired-english-m52-190731-145204-cell1_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`503ed3210428adf954209ab784a5e01e2ad413cd1e343785a3c33b9c93221588`|
|boyden419|`a274b18c-ae6e-44b2-aa1f-f7c060887661`|`sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-419-1-7_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`7525f37a2db105e1c7af0deb8206a5ea43af610cfba7e198a82e016726d8b16c`|
|kampff9|`3451a737-b7e3-427e-a6a1-14a5b3ad02cf`|`sub-paired-kampff/sub-paired-kampff_ses-paired-kampff-2015-09-03-Pair-9-0A_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`8abeb5b56d7f29450eee16020812b12708f6b10dc833fef4f257183a60fa4eb3`|
|kampff14|`e4a54ebe-9677-41d0-8f1f-d2d2ad3ffb73`|`sub-paired-kampff/sub-paired-kampff_ses-paired-kampff-c14_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`6d652b4d6daff0e69a375173731f30f0726259a7652ba33303f333d2b6390b12`|
|boyden509|`332cea7e-f896-4ebe-a36c-fff0886e55ec`|`sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-509-1-1_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`456f7c831bf7ffa22e402199760db1a590b840eeee3a20028d034e3d81d0094c`|
|boyden513|`7f854fb2-e068-4879-9a8c-a5f47cad6492`|`sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-513-1-1_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`fefbe6aadf5a3640b1935ec9221108ae221bf3219c71e8147fd4b78b3d0c3c83`|
|boyden915|`5d48dc45-2dc4-422c-a291-32ed9a3787d5`|`sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-915-8-1_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`45d4247d34675daf508660daebc302dcf84eafec48aaefd26b683eabf5bdbc9a`|
|boyden1103|`59970834-bd6d-4ca7-aa2e-7a93995db371`|`sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-1103-1-1_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`06fff809bb0f8262bcc4a73265037d241e8042904837fa79c95a46dd369fbaca`|
|boyden531|`0d57fb46-1d10-4ad4-9e8c-5aebcb8ac3f7`|`sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-531-2-1_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`342963c16408bdc6021c04273b970efa15b3d6ef5b9b5e6a0ea28d9af56e5d77`|
|boyden624|`4f9b4608-1915-423e-b8e9-425725600d6f`|`sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-624-2-1_ecephys.nwb`|30 s [0, 900000), 30 kHz, 32 ch|`a58a49b23ccc81d4391cb98dcf5f1a61894f841d3e14158394c4aadc2343422a`|

## Two fresh runs on Windows

Save the five files below in a fresh folder, or use `generative-spike-sorter/scripts/kiasort_handoff` from the approved Janus checkout. Use the [official installation guide](https://github.com/banaiek/KIASORT/blob/5df7aa089a72d5d83049d316ee6ddaca516893e9/Instructions/Installation_Guide.pdf) for toolboxes. Start PowerShell there with Git, R2024b `matlab` and the same working 64-bit Python environment as before (`h5py`, `requests`, NumPy and `umap-learn`). For a new environment install those with `python -m pip install h5py requests numpy umap-learn`. The commands use the base executable and the active environment's site-packages because MATLAB rejected the Windows `uv` launcher. Stop at any error.

```powershell
git clone https://github.com/banaiek/KIASORT.git KIASORT
if ($LASTEXITCODE) { throw 'clone failed' }
git -C KIASORT switch --detach 5df7aa089a72d5d83049d316ee6ddaca516893e9
if ($LASTEXITCODE) { throw 'checkout failed' }
$env:KIA_PY = python -c "import sys; print(sys._base_executable)"
$env:PYTHONPATH = python -c "import sysconfig; print(sysconfig.get_path('purelib'))"
python fetch_voltage_only.py
if ($LASTEXITCODE) { throw 'fetch failed' }
foreach ($run in 'replay1','replay2') {
    matlab -singleCompThread -batch "pyenv('Version',getenv('KIA_PY'),'ExecutionMode','InProcess'); run_kiasort_batch('$run')"
    if ($LASTEXITCODE) { throw "$run failed" }
}
python export_kiasort.py
```

You may copy the already verified `voltage` folder instead of fetching it again. The runner checks the registered `batch.json` hash, all 16 voltage and geometry hashes and the clean pin. Both runs use one CPU thread and seed 0. Each starts a new MATLAB process and refuses an existing output directory. Don't resume a partial batch or copy any old outputs.

### `opened_16_manifest.json`

```json
[
  {
    "key": "m108",
    "dandiset": "000618",
    "asset_id": "6864d7f3-08cf-4ae9-bf47-bf29048b7f7b",
    "path": "sub-paired-english/sub-paired-english_ses-paired-english-m108-191125-163508_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/a4c/525/a4c525eb-8f49-4161-a56a-ca0e99bedfbb",
    "size": 1954391704,
    "etag": "38510424d9f39a5b90dcfefce2d273c3-30",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "92a6334379aed38c208f6f18fbf9cae1fa5e05767e3d2043dc7e8362effee88d",
    "xyz_sha256": "1f238bcca15f53e44c0def317b60eb783106b61774c956a7d2c5f2bc37a03d98"
  },
  {
    "key": "m57",
    "dandiset": "000618",
    "asset_id": "172f686e-2352-452f-9677-bd6d84b5fd4e",
    "path": "sub-paired-english/sub-paired-english_ses-paired-english-m57-191105-141906_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/9eb/63a/9eb63a04-478a-412c-a244-6c8b39fd11c0",
    "size": 387911744,
    "etag": "5d659c13b785b24e7bbc9530e9f30a21-6",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "804860783ea1aa29bceec00320a95fa56997bb6dbdf7e73627efaed9dfad4967",
    "xyz_sha256": "1f238bcca15f53e44c0def317b60eb783106b61774c956a7d2c5f2bc37a03d98"
  },
  {
    "key": "m14",
    "dandiset": "000618",
    "asset_id": "d640df3f-a20f-4a2e-96d3-7e439273bc5d",
    "path": "sub-paired-english/sub-paired-english_ses-paired-english-m14-190326-155432_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/456/dc8/456dc80a-289d-4a9a-a12a-ce6492a90d45",
    "size": 571278288,
    "etag": "d561587c351af4717ac6eb7f003d0c61-9",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "2f82a07f75b683a31ca69cd638400154d2217f6e3fc988c63949b22229520775",
    "xyz_sha256": "1f238bcca15f53e44c0def317b60eb783106b61774c956a7d2c5f2bc37a03d98"
  },
  {
    "key": "m113",
    "dandiset": "000618",
    "asset_id": "e5844f6e-b5cb-4dd0-8082-89daead209de",
    "path": "sub-paired-english/sub-paired-english_ses-paired-english-m113-191125-204935_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/7fc/6e7/7fc6e759-5ab7-4b4d-a0c0-5d2a83b930f9",
    "size": 617889832,
    "etag": "2d3c7ab41915308b5df84d9c749f8198-10",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "c9cdae315e1ac909c0abc6c05c9c5f86f9ddf97909dd680d972b92f946316687",
    "xyz_sha256": "1f238bcca15f53e44c0def317b60eb783106b61774c956a7d2c5f2bc37a03d98"
  },
  {
    "key": "m139",
    "dandiset": "000618",
    "asset_id": "24a55043-6f2b-4807-b13c-3285bfb07d9e",
    "path": "sub-paired-english/sub-paired-english_ses-paired-english-m139-200114-195433_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/4aa/744/4aa744b0-ccda-431b-8491-c5eaba267b49",
    "size": 747029080,
    "etag": "4f2ad968bf52d60f02781f04bb65668c-12",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "8d6e9c1d9c22367b3180b230d547fe498cdce2f619a9de0a238446a140767c49",
    "xyz_sha256": "1f238bcca15f53e44c0def317b60eb783106b61774c956a7d2c5f2bc37a03d98"
  },
  {
    "key": "m15",
    "dandiset": "000618",
    "asset_id": "7006db34-eb02-4453-b747-97ec1d3c4018",
    "path": "sub-paired-english/sub-paired-english_ses-paired-english-m15-190315-145422_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/285/0bc/2850bca9-d4d3-4097-b090-beb42746547a",
    "size": 893295688,
    "etag": "f52c774f69d75cd0c60b2e71156ce1b6-14",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "8893f7f5538068592cf33ab6c260047ceb551b84234028789d8661cc5e80be18",
    "xyz_sha256": "1f238bcca15f53e44c0def317b60eb783106b61774c956a7d2c5f2bc37a03d98"
  },
  {
    "key": "m52",
    "dandiset": "000618",
    "asset_id": "2df38d6e-2ef8-43f4-b2ea-0afa584e107e",
    "path": "sub-paired-english/sub-paired-english_ses-paired-english-m52-190731-145204-cell1_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/d1e/c2b/d1ec2be9-6554-473e-bcbd-bced4e57b5a7",
    "size": 1526644752,
    "etag": "8e87bd1ef443f51abc3a40ae146d08a8-23",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "503ed3210428adf954209ab784a5e01e2ad413cd1e343785a3c33b9c93221588",
    "xyz_sha256": "1f238bcca15f53e44c0def317b60eb783106b61774c956a7d2c5f2bc37a03d98"
  },
  {
    "key": "boyden419",
    "dandiset": "000618",
    "asset_id": "a274b18c-ae6e-44b2-aa1f-f7c060887661",
    "path": "sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-419-1-7_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/09a/438/09a438ea-11f0-4dba-88fd-b4f2674da908",
    "size": 949611016,
    "etag": "88b20b1b06aef846f6e7281ddc0b60f1-15",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "7525f37a2db105e1c7af0deb8206a5ea43af610cfba7e198a82e016726d8b16c",
    "xyz_sha256": "f7d5f096335860c12a8765eda051da8a1b0604c6b07b6a3f697722180be90650"
  },
  {
    "key": "kampff9",
    "dandiset": "000618",
    "asset_id": "3451a737-b7e3-427e-a6a1-14a5b3ad02cf",
    "path": "sub-paired-kampff/sub-paired-kampff_ses-paired-kampff-2015-09-03-Pair-9-0A_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/e4e/897/e4e897c9-36cb-4a5b-a587-cc3b4eaa68d4",
    "size": 1139284384,
    "etag": "81baf9b296d2c8bf081c9a87d8e5de36-17",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "8abeb5b56d7f29450eee16020812b12708f6b10dc833fef4f257183a60fa4eb3",
    "xyz_sha256": "88e50bb7b4ca8868a4aa671d917a10321de1346df40a5bf969f61ab7c61df572"
  },
  {
    "key": "kampff14",
    "dandiset": "000618",
    "asset_id": "e4a54ebe-9677-41d0-8f1f-d2d2ad3ffb73",
    "path": "sub-paired-kampff/sub-paired-kampff_ses-paired-kampff-c14_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/b59/2c4/b592c43f-38cc-4d0c-b85f-4cae62dfd011",
    "size": 2073941360,
    "etag": "76ddebd0098d7c39432786b9a95366bc-31",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "6d652b4d6daff0e69a375173731f30f0726259a7652ba33303f333d2b6390b12",
    "xyz_sha256": "41be7ef5970c63cb381b577c41d960c211d3fa7e6fff2ccbc32647b05e48d6ca"
  },
  {
    "key": "boyden509",
    "dandiset": "000618",
    "asset_id": "332cea7e-f896-4ebe-a36c-fff0886e55ec",
    "path": "sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-509-1-1_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/dd7/3f6/dd73f62e-ee9a-49cd-8e52-70a6198cca77",
    "size": 934606736,
    "etag": "f556cde5ec9ffa6ab95bf341f7ec1ac7-14",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "456f7c831bf7ffa22e402199760db1a590b840eeee3a20028d034e3d81d0094c",
    "xyz_sha256": "2bb31f3be50252a90e09ec840fc08fe31ffa55c9fa4dc4b48fc79ed2ca45a007"
  },
  {
    "key": "boyden513",
    "dandiset": "000618",
    "asset_id": "7f854fb2-e068-4879-9a8c-a5f47cad6492",
    "path": "sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-513-1-1_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/070/f7a/070f7a04-eded-4817-af01-e0dbfc6156cf",
    "size": 926298976,
    "etag": "dc44f7f66cc481c4c52967375a620937-14",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "fefbe6aadf5a3640b1935ec9221108ae221bf3219c71e8147fd4b78b3d0c3c83",
    "xyz_sha256": "1dccaf754820581234647faeff0413fbb5a9b69368aa8301d2b2a1f269f66869"
  },
  {
    "key": "boyden915",
    "dandiset": "000618",
    "asset_id": "5d48dc45-2dc4-422c-a291-32ed9a3787d5",
    "path": "sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-915-8-1_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/a83/6b7/a836b78f-e323-40b7-ad57-bc05041a23df",
    "size": 762410576,
    "etag": "b80137045384776c93738bfbe2bce9db-12",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "45d4247d34675daf508660daebc302dcf84eafec48aaefd26b683eabf5bdbc9a",
    "xyz_sha256": "7a9c3d46c8843ece256ad35c34636016359b56e2dc6039647bd3aadcf102c1c6"
  },
  {
    "key": "boyden1103",
    "dandiset": "000618",
    "asset_id": "59970834-bd6d-4ca7-aa2e-7a93995db371",
    "path": "sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-1103-1-1_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/02c/8ff/02c8ff72-8f8f-4a59-9196-f8ca61bd233c",
    "size": 743479224,
    "etag": "218847ccc682686a5d3d7cba287be4f2-12",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "06fff809bb0f8262bcc4a73265037d241e8042904837fa79c95a46dd369fbaca",
    "xyz_sha256": "f19ba7a874296138d6b5946e24d3cfea61b0b0b5efea2fe7bb48bb5488bc0cea"
  },
  {
    "key": "boyden531",
    "dandiset": "000618",
    "asset_id": "0d57fb46-1d10-4ad4-9e8c-5aebcb8ac3f7",
    "path": "sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-531-2-1_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/4fb/81a/4fb81aec-cc64-4339-813e-5d915ad9adfe",
    "size": 1159947352,
    "etag": "e3d72514709764a443aa5c012252d7a7-18",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "342963c16408bdc6021c04273b970efa15b3d6ef5b9b5e6a0ea28d9af56e5d77",
    "xyz_sha256": "21fc6ba7eb2bb2e43b3b5d72c424d314e87552d141a1e7cffbfe2df75144fc39"
  },
  {
    "key": "boyden624",
    "dandiset": "000618",
    "asset_id": "4f9b4608-1915-423e-b8e9-425725600d6f",
    "path": "sub-paired-boyden/sub-paired-boyden_ses-paired-boyden32c-624-2-1_ecephys.nwb",
    "url": "https://dandiarchive.s3.amazonaws.com/blobs/400/173/4001733b-d6a9-4b40-9cd2-91b78aa4510d",
    "size": 925007456,
    "etag": "ccae3bcf57c0fa2674af7e6732f8ef8a-14",
    "sample_rate_hz": 30000.0,
    "channels": 32,
    "slice": [
      0,
      900000
    ],
    "dtype": "<i2",
    "conversion_uv": 1000000.0,
    "offset_uv": 0.0,
    "source_sha256": "a58a49b23ccc81d4391cb98dcf5f1a61894f841d3e14158394c4aadc2343422a",
    "xyz_sha256": "47b917ceef81b8ca80e4183f2f7e5b778d9802da48f7908bc0ac6953c13031dd"
  }
]
```

### `fetch_voltage_only.py`

```python
"""Stream only the registered extracellular slice and coordinates. No NWB download."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import h5py
import numpy as np
import requests


class Ranges(io.RawIOBase):
    """HDF5 file-object backend. No read-ahead, fallback GET or page cache."""
    def __init__(self, session, row):
        self.session, self.row, self.pos = session, row, 0

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.row['size'])[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buf):
        size = self.row['size']
        n = min(len(buf), size - self.pos)
        if n <= 0:
            return 0
        interval = f'{self.pos}-{self.pos+n-1}'
        headers = {'Range': 'bytes=' + interval, 'If-Match': '"' + self.row['etag'] + '"',
                   'Accept-Encoding': 'identity'}
        with self.session.get(self.row['url'], headers=headers, stream=True, timeout=90) as r:
            if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {interval}/{size}':
                raise IOError(f'expected exact range {interval}, HTTP {r.status_code}')
            if r.raw.readinto(buf) != n:
                raise IOError('short range')
        self.pos += n
        return n


def export(session, row, folder):
    key = row['key']
    if not re.fullmatch('[a-zA-Z0-9_-]+', key):
        raise ValueError('invalid recording key')
    fs, channels = row['sample_rate_hz'], row['channels']
    start, stop = row['slice']
    if start != 0 or stop != 30*fs or row['dtype'] != '<i2':
        raise ValueError('expected first 30 s of int16')
    with Ranges(session, row) as source, h5py.File(source, 'r') as f:
        data = f['acquisition/ElectricalSeries/data']
        if (data.dtype != np.dtype('<i2') or data.shape[1:] != (channels,)
                or data.shape[0] < stop or data.attrs['conversion']*1e6 != row['conversion_uv']
                or data.attrs['offset']*1e6 != row['offset_uv']):
            raise ValueError(f'{key}: wrong acquisition')
        table = f['general/extracellular_ephys/electrodes']
        xyz = np.column_stack([table[c][:] for c in 'xyz']).astype('<f8', copy=False)
        if (xyz.shape != (channels, 3) or not np.isfinite(xyz).all()
                or sha256(xyz).hexdigest() != row['xyz_sha256']):
            raise ValueError(f'{key}: wrong electrode coordinates')
        raw = data[:stop]
    if sha256(raw).hexdigest() != row['source_sha256']:
        raise ValueError(f'{key}: voltage SHA-256 mismatch')
    # C order: all contacts at t=0, then t=1, ...; xyz triplets in ADC order.
    raw.tofile(folder / (key + '.bin'))
    xyz.tofile(folder / (key + '.xyz'))
    np.savetxt(folder / (key + '.csv'), np.column_stack([np.arange(channels), xyz]),
               header='channel_zero_based,x_um,y_um,z_um', delimiter=',', comments='')
    print(key, row['source_sha256'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('opened_16_manifest.json'))
    parser.add_argument('--out', type=Path, default=Path('voltage'))
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_bytes())
    if not rows or len({r['key'] for r in rows}) != len(rows):
        raise ValueError('empty or repeated manifest key')
    args.out.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for row in rows:
            export(session, row, args.out)
    # This file is the batch entry point. Do not copy URLs or NWB files to the runner.
    fields = ('key', 'sample_rate_hz', 'channels', 'source_sha256', 'xyz_sha256')
    (args.out / 'batch.json').write_text(json.dumps([{k: r[k] for k in fields} for r in rows]),
                                         encoding='utf-8')


if __name__ == '__main__':
    main()
```

### `export_kiasort.py`

```python
"""Export one completed KIASORT run from MATLAB's configured Python."""
from hashlib import sha256
import json
from pathlib import Path


def writer_rows(row):
    """Counts returned by the one upstream writer call, attested after normal return."""
    writer = row.get('writer')
    if (not isinstance(writer, dict) or writer.keys() != {'completed', 'spike_idx', 'unifiedLabels'}
            or writer['completed'] is not True or type(writer['spike_idx']) is not int
            or type(writer['unifiedLabels']) is not int
            or not 0 <= writer['spike_idx'] == writer['unifiedLabels']):
        raise ValueError('missing or inconsistent completed writer counts')
    return writer['spike_idx']


def _vector(folder, name):
    import h5py
    import numpy as np
    path = folder / f'{name}.h5'
    with h5py.File(path, 'r') as source:
        data = source.get(name)
        if (not isinstance(data, h5py.Dataset) or data.shape is None
                or not (data.ndim == 1 or (data.ndim == 2 and 1 in data.shape))
                or data.dtype.kind not in 'iuf'):
            raise ValueError(f'{path}: expected numeric vector /{name}')
        values = data[...].reshape(-1)
    # Compare in Python so narrow dataset types never have to represent the bounds.
    if values.size and not (-2**53 < values.min().item() and values.max().item() < 2**53):
        raise ValueError(f'{path}: expected finite values within MATLAB integer precision')
    if values.dtype.kind == 'f' and (values != np.trunc(values)).any():
        raise ValueError(f'{path}: expected exact integers')
    return values.astype('<i8', copy=False)


def export_row(out, metadata):
    import numpy as np

    row = json.loads(metadata)
    folder = Path(out) / 'RES_Sorted'
    count = writer_rows(row)
    if 'zero_units' in row or 'trains' in row:
        raise ValueError('unexpected predictions in MATLAB metadata')
    if count == 0 and folder.is_dir() and not any(folder.iterdir()):
        row.update(trains={}, zero_units=dict(kind='writer_empty', rows=0))
        return json.dumps(row, allow_nan=False, separators=(',', ':'))
    if not all((folder / f'{name}.h5').is_file() for name in ('spike_idx', 'unifiedLabels')):
        raise ValueError(f'{folder}: missing final HDF5 pair; cannot infer zero units')
    idx = _vector(folder, 'spike_idx')
    labels = _vector(folder, 'unifiedLabels')
    # kiaSort_main_sortData stores one-based local index + start_sample - 1.
    if not idx.size == labels.size == count or (idx < 1).any() or (idx > 30 * row['sample_rate_hz']).any():
        raise ValueError(f'{folder}: inconsistent lengths or invalid one-based samples')
    trains = {}
    for unit in np.unique(labels[labels >= 0]):
        samples = idx[labels == unit]
        samples.sort()
        samples -= 1
        if (samples[1:] == samples[:-1]).any():
            raise ValueError(f'{folder}: duplicate sample in unit {unit}')
        trains[f'u{unit}'] = samples.tolist()
    if not trains:
        # Hash the validated vectors, not HDF5 container metadata that can vary by run.
        row['zero_units'] = dict(kind='hdf5', rows=idx.size, spike_idx_sha256=sha256(idx).hexdigest(),
                                 unifiedLabels_sha256=sha256(labels).hexdigest())
    row['trains'] = trains
    return json.dumps(row, allow_nan=False, separators=(',', ':'))


def compare_replays(first, second):
    """Contributor preflight only. Local ingest independently validates every receipt."""
    keys = [a['key'] for a in json.loads(Path(__file__).with_name('opened_16_manifest.json').read_bytes())]
    previous = previous_id = None
    for path in (first, second):
        data = path.read_bytes()
        rows = json.loads(data)
        if [r['key'] for r in rows] != keys or len({r['replay_id'] for r in rows}) != 1:
            raise ValueError(f'{path}: wrong panel or mixed runs')
        run = rows[0]['replay_id']
        for row in rows:
            writer_rows(row)
            del row['replay_id'], row['wall_seconds']
        if previous is not None and (run == previous_id or rows != previous):
            raise ValueError('need two fresh runs with matching predictions and evidence')
        trains = json.dumps({r['key']: r['trains'] for r in rows}, sort_keys=True).encode()
        print(path, 'archive', sha256(data).hexdigest(), 'trains', sha256(trains).hexdigest())
        previous, previous_id = rows, run


if __name__ == '__main__':
    compare_replays(Path('replay1/handoff.json'), Path('replay2/handoff.json'))
```

### `saveh5SpikeData.m`

```matlab
function currentSize = saveh5SpikeData(outputFolder, sorted_out, prevSize)
% ADR-33: observe the sole 120 s sorting chunk, not the 30 sample chunks.
% The package contains a byte-identical copy of the pinned upstream writer.
proof = fullfile(fileparts(outputFolder),'writer.mat');
assert(~isfile(proof) && all(prevSize == 0),'Unexpected additional writer call');
currentSize = adr33.saveh5SpikeData(outputFolder, sorted_out, prevSize);
fields = fieldnames(sorted_out);
spike_idx = currentSize(strcmp(fields,'spike_idx'));
unifiedLabels = currentSize(strcmp(fields,'unifiedLabels'));
assert(isscalar(spike_idx) && isequal(spike_idx,unifiedLabels),'Missing or unequal writer counts');
% Preserve integer JSON tokens even for large counts returned as doubles.
spike_idx = int64(spike_idx);
unifiedLabels = int64(unifiedLabels);
save(proof,'spike_idx','unifiedLabels');
end
```

### `run_kiasort_batch.m`

```matlab
function run_kiasort_batch(replay)
% ADR-33 opened panel only. Start a fresh MATLAB process for each replay.
assert(~isMATLABReleaseOlderThan('R2024b'),'MATLAB R2024b or newer required');
assert(ismember(string(replay),["replay1","replay2"]),'Specify replay1 or replay2');
pin = '5df7aa089a72d5d83049d316ee6ddaca516893e9';
repo = fullfile(pwd,'KIASORT');
[rc,rev] = system('git -C KIASORT rev-parse HEAD');
assert(rc == 0 && strcmp(strtrim(rev),pin),'Wrong KIASORT revision');
[rc,dirty] = system('git -C KIASORT status --porcelain');
assert(rc == 0 && isempty(dirty),'Use a clean checkout');
addpath(repo,'-begin');
assert(strcmp(which('run_kiasort_nogui'),fullfile(repo,'run_kiasort_nogui.m')));
assert(strcmp(which('kiaSort_main_sortData'),fullfile(repo,'kiaSort_main_sortData.m')));
assert(strcmp(which('saveh5SpikeData'),fullfile(pwd,'saveh5SpikeData.m')));
for name = {'NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'}
    setenv(name{1},'1');
end
umap = py.importlib.import_module('umap');
np = py.importlib.import_module('numpy');
pyver = char(py.sys.version);
umapver = char(py.getattr(umap,'__version__'));
insert(py.sys.path,int32(0),pwd);
exporter = py.importlib.import_module('export_kiasort');
assert(strcmp(char(py.getattr(exporter,'__file__')),fullfile(pwd,'export_kiasort.py')));
manifest = fullfile('voltage','batch.json');
assert(strcmp(filehash(manifest),'2f4e4323540014089875a4d3f2d37d48e4de4b7081b4152823f709cc59854f5d'), ...
    'Expected the registered opened 16 batch from fetch_voltage_only.py');
rows = jsondecode(fileread(manifest));
folder = fullfile(pwd,char(replay));
assert(~isfolder(folder),'Use a fresh output directory for each replay');
package = fullfile(folder,'+adr33');
mkdir(package);
original = fullfile(repo,'saveh5SpikeData.m');
writerFile = fullfile(package,'saveh5SpikeData.m');
copyfile(original,writerFile);
addpath(folder,'-begin');
assert(strcmp(which('adr33.saveh5SpikeData'),writerFile) && strcmp(filehash(writerFile),filehash(original)));
replayId = char(java.util.UUID.randomUUID());
batch = cell(numel(rows),1);
for i = 1:numel(rows)
    a = rows(i);
    assert(~isempty(regexp(a.key,'^[A-Za-z0-9_-]+$','once')));
    base = fullfile(pwd,'voltage',a.key);
    bin = [base '.bin'];
    assert(strcmp(filehash(bin),a.source_sha256) && strcmp(filehash([base '.xyz']),a.xyz_sha256));
    assert(dir(bin).bytes == 2*a.channels*30*a.sample_rate_hz);
    fid = fopen([base '.xyz'],'rb','ieee-le');
    channel_locations = fread(fid,[3 Inf],'double')';
    fclose(fid);
    assert(isequal(size(channel_locations),[a.channels 3]));
    channel_mapping = (1:a.channels)';
    channel_inclusion = true(a.channels,1);
    out = fullfile(folder,a.key);
    mkdir(out);
    map = fullfile(out,'channel_map.mat');
    save(map,'channel_mapping','channel_inclusion','channel_locations');
    cfg = struct('numChannels',a.channels,'samplingFrequency',a.sample_rate_hz, ...
        'dataType','int16','useGPU',false,'parallelProcessing',false,'umapSeed',0, ...
        'numSampleChunks',30);
    rng(0,'twister');
    np.random.seed(int32(0));
    timer = tic;
    run_kiasort_nogui(bin,out,map,cfg);
    seconds = toc(timer);
    % A writer return alone is not a completed sort. Never catch a run failure.
    writer = load(fullfile(out,'writer.mat'),'spike_idx','unifiedLabels');
    writer.completed = true;
    % Encode integer settings without changing the inputs passed to KIASORT.
    cfg.numChannels = int64(cfg.numChannels);
    cfg.samplingFrequency = int64(cfg.samplingFrequency);
    cfg.umapSeed = int64(cfg.umapSeed);
    cfg.numSampleChunks = int64(cfg.numSampleChunks);
    receipt = struct('key',a.key,'source_sha256',a.source_sha256,'xyz_sha256',a.xyz_sha256, ...
        'kiasort_commit',pin,'kiasort_git_sha',pin,'matlab_version',version, ...
        'python_version',pyver,'umap_version',umapver,'sample_rate_hz',cfg.samplingFrequency, ...
        'wall_seconds',seconds,'profile','adr33_30_chunks','overrides',cfg,'reference_access',false, ...
        'replay_id',replayId,'writer',writer);
    batch{i} = char(exporter.export_row(out,jsonencode(receipt)));
end
[rc,dirty] = system('git -C KIASORT status --porcelain');
assert(rc == 0 && isempty(dirty),'KIASORT checkout changed during run');
fid = fopen(fullfile(folder,'handoff.json'),'w','n','UTF-8');
assert(fid>=0);
fprintf(fid,'[%s]\n',strjoin(batch,','));
assert(fclose(fid)==0);
end

function value = filehash(path)
fid = fopen(path,'rb');
assert(fid>=0);
md = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    bytes = fread(fid,1048576,'*int8');
    if ~isempty(bytes), md.update(bytes); end
end
fclose(fid);
value = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2)',1,[]));
end
```

## Return format and checks

Attach `replay1/handoff.json` and `replay2/handoff.json` in one ZIP preserving both folder names. Include both archive and train SHA-256 values printed by `python export_kiasort.py`. Each file is a JSON array with one object per recording:

```text
{key:string, source_sha256:hex64, xyz_sha256:hex64, kiasort_commit:hex40,
 kiasort_git_sha:hex40, matlab_version:string, python_version:string,
 umap_version:string, sample_rate_hz:30000, wall_seconds:positive number,
 profile:"adr33_30_chunks", replay_id:UUID, reference_access:false,
 writer:{completed:true,spike_idx:int,unifiedLabels:int},
 overrides:{numChannels:32,samplingFrequency:30000,dataType:"int16",
            useGPU:false,parallelProcessing:false,umapSeed:0,numSampleChunks:30},
 trains:{unit_id:[sample_idx_30khz, ...], ...}}
```

- Check both input digests before each run. Each `.bin` is 57,600,000 bytes. `.xyz` is little-endian float64 triplets by contact. Check both revision fields equal the clean Git pin.
- `unit_id` is `u` plus the uncurated nonnegative unified label. Use strictly increasing **zero-based** integer indices in [0,900000), including singleton arrays. No crop, shifts, resampling, unions or reference-based selection. Our scorer divides by two and crops to [150,449850) at 15 kHz.
- The kit's `saveh5SpikeData.m` calls a SHA-256-checked, byte-identical copy of the upstream writer under `+adr33`. It records the returned field lengths in `writer.mat` once per recording. `completed:true` is added only after the root runner returns normally. The writer skips empty arrays. Two zero counts and an existing empty `RES_Sorted` yield `trains:{}` with `zero_units:{kind:"writer_empty",rows:0}`. A missing directory, one missing file, or missing files after a positive count fail.
- Otherwise both final HDF5 datasets (`/spike_idx` and `/unifiedLabels`) must be readable, exact integer vectors of the observed length. Empty vectors or all-negative labels yield `zero_units:{kind:"hdf5",rows:int,spike_idx_sha256:hex64,unifiedLabels_sha256:hex64}`. Hash the one-based indices and labels as little-endian signed 64-bit integers. Never supply empty files or use logs or intermediate tables as evidence.
- The two fresh IDs and wall times are excluded from prediction comparison. Evidence, versions and trains must agree. Report CPU, toolboxes and any warnings. Confirm zero reference access and no tuning. Stop and report the key and error if a check fails.

Do not attach NWBs, voltages, MAT files or references. We verify the inputs, profile, provenance and replay equality here before accepting results.

## Maintainer verification only

Contributors: stop above. This script uses the Janus checkout and local opened references. Do not run it or include it in the ZIP.

### `ingest_kiasort.py`

```python
"""Verify official exports. Sealed mode stages predictions only; it cannot score."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .export_kiasort import writer_rows
else:
    from export_kiasort import writer_rows

ROOT = Path(__file__).resolve().parents[2]
OPENED = Path(__file__).with_name('opened_16_manifest.json')
PIN = '5df7aa089a72d5d83049d316ee6ddaca516893e9'
PROFILE = 'adr33_30_chunks'
CHUNKS = 30
MIN_RELEASE = '2024b'
VERSIONS = ('matlab_version', 'umap_version', 'python_version')
RECEIPT_FIELDS = {'key', 'source_sha256', 'xyz_sha256', 'sample_rate_hz', 'kiasort_commit',
                  'kiasort_git_sha', 'profile', 'overrides', 'reference_access', 'wall_seconds',
                  'writer', 'replay_id', *VERSIONS}
ARCHIVE_FIELDS = RECEIPT_FIELDS | {'trains'}
EMPTY_SHA256 = sha256(b'').hexdigest()
QUALIFICATION = ROOT.parent / '.work/qualification'
# Local-only bindings, never sent to MATLAB. Hash contiguous 15 kHz tick arrays.
REFERENCES = {
    'm108': ('2026-12-14-bio-v3', '44f401c5acab6f5e923ec2b0a62a3e8b75a237cbd3f07c118fa94a7c68af4864'),
    'm57': ('2026-12-14-bio-v3', 'e88b434e509a9a1362d315efe3d3c4424607ca07add252edf4933f2c005a7dff'),
    'm14': ('2026-12-14-bio-v3', 'edc2112b836e6d1402d098f1fe21dfae23ab831635a062a96be33922f14c99c9'),
    'm113': ('2026-12-14-bio-v3', '178feeea25828ee7e1817340305de37ea4509275993c41a7c144e75a10663ff0'),
    'm139': ('2026-12-14-bio-v3', '01d5f62ec8edc128802be63b5ae84730321bc4a64ec7001f6892cbd94de0d727'),
    'm15': ('2026-12-14-recall-v4', '6cababd86f940c972c8a1f44d18e6ab46c8bd831853a16540513dd18884ddec5'),
    'm52': ('2026-12-14-recall-v4', '973d4cd3996570a39f06ee3c81c00fbb8b21997c2fae8e2b38033805c3cfeba1'),
    'boyden419': ('2026-12-14-recall-v4', '353f1938987b25312facadd5f0de31430b91172d54ed6974307785388cae9c14'),
    'kampff9': ('2026-12-15-autopsy-v4', 'e0a7ef84d3e10618a066e07eba6f5a0c654815873e8988641bc93ee7f50f6e49'),
    'kampff14': ('2026-12-15-autopsy-v4', 'c8bbae1f41b0c51c580a4035c00e60b98f2f083f7e3ef73add3af80db62d2619'),
    'boyden509': ('2026-12-15-autopsy-v4', '63a8688167c249613ba44a7c598835af000248a72419121b45a28e8e74538f86'),
    'boyden513': ('2026-12-15-autopsy-v4', 'f502296f220f622741283c13e3c84dda3ff1535f2985cf4fbbcb3caaf096b2f2'),
    'boyden915': ('2026-12-15-janus-v6', 'bf8d5911e2da4c7a118ba73a26bb63244aa312ef22b5f01681aa5ad4addffacf'),
    'boyden1103': ('2026-12-15-janus-v6', '0551089abbdf6b1a58f522717507463fe1d4d3ff5e5a8563caac30dac3cd2f04'),
    'boyden531': ('2026-12-15-janus-v6', '8e52cfd0459a6be711317f29b584465d37d19e6e81e924b534f405cafa35c9d2'),
    'boyden624': ('2026-12-15-janus-v6', '183321c43417db8cd694f98cdc4542b9e57e7237080d8355f9a4ddd221d62bf9'),
}


def reference(key, root=QUALIFICATION):
    import numpy as np
    folder, digest = REFERENCES[key]
    ticks = np.load(root / folder / f'{key}-opened.npy', allow_pickle=False)
    if sha256(ticks).hexdigest() != digest:
        raise ValueError(f'{key}: changed reference')
    return ticks


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON field')
    return result


def _read_index(path):
    # Bind the receipt to the exact bytes that were parsed, not a second read.
    data = path.read_bytes()
    rows = json.loads(data, object_pairs_hook=unique)
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected nonempty JSON array')
    if any(not isinstance(row, dict) or not isinstance(row.get('key'), str)
           or not row['key'].strip() for row in rows):
        raise ValueError('expected recording objects with nonempty keys')
    return unique([(row['key'], row) for row in rows]), sha256(data).hexdigest()


def indexed(path):
    return _read_index(path)[0]


def require_approved(policy):
    """ADR-33 covers only the fixed opened panel, including its ADR-32 replay check."""
    registration = policy.get('short_input_resolution')
    expected = dict(decision='ADR-33', status='approved', pin=PIN, profile=PROFILE,
                    numSampleChunks=CHUNKS, minimum_matlab='R' + MIN_RELEASE,
                    upstream_issue='https://github.com/banaiek/KIASORT/issues/3')
    if (policy['pin'] != PIN or registration != expected or type(registration['numSampleChunks']) is not int):
        raise ValueError('no approved ADR-33 short-input resolution registered for this pin')


def _approved_sealed_manifest(policy, panel):
    """Return the manifest digest authorized for this v6 protocol, never by ADR-33."""
    if panel.get('status') != 'UNFROZEN':
        raise ValueError('sealed v6 is frozen unless explicitly UNFROZEN')
    approval = policy.get('sealed_authorization')
    panel_id = panel.get('panel_id')
    protocol = panel.get('protocol_sha256')
    if (not isinstance(approval, dict) or approval.get('status') != 'approved'
            or not isinstance(approval.get('decision'), str)
            or not re.fullmatch(r'ADR-[1-9][0-9]*', approval['decision'])
            or approval['decision'] == 'ADR-33'
            or policy.get('pin') != PIN or approval.get('pin') != PIN
            or approval.get('profile') != PROFILE
            or not isinstance(panel_id, str) or not panel_id.strip() or approval.get('panel_id') != panel_id
            or not isinstance(protocol, str) or not re.fullmatch('[a-f0-9]{64}', protocol)
            or approval.get('protocol_sha256') != protocol):
        raise ValueError('explicit sealed-panel KIASORT approval required; ADR-33 is opened-only')
    return approval.get('manifest_sha256')


def _canonical_sha256(value):
    return isinstance(value, str) and bool(re.fullmatch('[a-f0-9]{64}', value))


def _supported_matlab(version):
    match = re.fullmatch(r'\d+(?:\.\d+)+ \(R(\d{4}[ab])\)(?: Update \d+)?', version)
    return match and match[1] >= MIN_RELEASE


def replay_id(rows):
    ids = {row['replay_id'] for row in rows.values()}
    if len(ids) != 1:
        raise ValueError('mixed replay IDs')
    return ids.pop()


def verify_metadata(row, asset, *, archive=False):
    """Validate the official receipt independently of its exported trains."""
    key = asset['key']
    overrides = dict(numChannels=asset['channels'], samplingFrequency=30000, dataType='int16',
                     useGPU=False, parallelProcessing=False, umapSeed=0, numSampleChunks=CHUNKS)
    if not isinstance(row, dict):
        raise ValueError(f'{key}: expected official receipt object')
    fields = ARCHIVE_FIELDS if archive else RECEIPT_FIELDS
    if 'zero_units' in row:
        fields = fields | {'zero_units'}
    elif not archive and 'cropped_out_units' in row:
        if type(row['cropped_out_units']) is not int or row['cropped_out_units'] <= 0:
            raise ValueError(f'{key}: expected a positive count of cropped units')
        fields = fields | {'cropped_out_units'}
    if row.keys() != fields:
        raise ValueError(f'{key}: expected official receipt fields')
    wall = row['wall_seconds']
    if (row['key'] != key
            or not _canonical_sha256(asset.get('source_sha256'))
            or not _canonical_sha256(asset.get('xyz_sha256'))
            or row['source_sha256'] != asset['source_sha256']
            or row['xyz_sha256'] != asset['xyz_sha256'] or asset['slice'] != [0, 900000]
            or type(row['sample_rate_hz']) is not int or row['sample_rate_hz'] != 30000
            or asset['sample_rate_hz'] != 30000
            or row['kiasort_commit'] != PIN or row['kiasort_git_sha'] != PIN
            or row['profile'] != PROFILE or row['overrides'] != overrides
            or not isinstance(row['replay_id'], str)
            or not re.fullmatch(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}', row['replay_id'])
            or any(type(row['overrides'][k]) is not type(v) for k, v in overrides.items())
            or row['reference_access'] is not False or type(wall) not in (int, float, Fraction)
            or not math.isfinite(wall) or wall <= 0
            or any(not isinstance(row[k], str) or not row[k].strip() for k in VERSIONS)
            or not _supported_matlab(row['matlab_version'])):
        raise ValueError(f'{key}: nonqualifying receipt')
    count = writer_rows(row)
    if 'zero_units' not in row:
        if not count or row.get('cropped_out_units', 0) > count:
            raise ValueError(f'{key}: predictions contradict writer counts')
        return
    proof = row['zero_units']
    if not isinstance(proof, dict) or type(proof.get('rows')) is not int or proof['rows'] != count:
        raise ValueError(f'{key}: invalid zero-unit count')
    if proof == {'kind': 'writer_empty', 'rows': 0}:
        return
    hashes = ('spike_idx_sha256', 'unifiedLabels_sha256')
    if (proof.keys() != {'kind', 'rows', *hashes} or proof['kind'] != 'hdf5'
            or any(not isinstance(proof[k], str) or not re.fullmatch('[a-f0-9]{64}', proof[k])
                   or (proof[k] == EMPTY_SHA256) != (count == 0) for k in hashes)):
        raise ValueError(f'{key}: invalid zero-unit evidence')


def verify(row, asset):
    verify_metadata(row, asset, archive=True)
    key = asset['key']
    if not isinstance(row['trains'], dict):
        raise ValueError(f'{key}: expected trains object')
    # Test the raw output, not trains remaining after the scoring crop.
    if (not row['trains']) != ('zero_units' in row):
        raise ValueError(f'{key}: zero-unit evidence must accompany exactly an empty export')
    trains = {}
    for unit, samples in row['trains'].items():
        if (not re.fullmatch(r'u(?:0|[1-9][0-9]*)', unit) or not isinstance(samples, list) or not samples
                or any(type(t) is not int or not 0 <= t < 900000 for t in samples)
                or any(a >= b for a, b in zip(samples, samples[1:]))):
            raise ValueError(f'{key}/{unit}: expected strictly increasing zero-based samples')
        ticks = [t/2 for t in samples if 300 <= t < 899700]
        if ticks:
            trains[unit] = ticks
    if sum(map(len, row['trains'].values())) > row['writer']['spike_idx']:
        raise ValueError(f'{key}: more predictions than writer rows')
    return trains


def ingest(args):
    opened, manifest_digest = _read_index(OPENED)
    state = json.loads((ROOT / 'planning/state.json').read_bytes(), object_pairs_hook=unique)
    policy = state['release_policy']['kiasort']
    if args.mode == 'sealed':
        approved_digest = _approved_sealed_manifest(policy, state['pre_seal_v6'])
        if not args.manifest or not args.out:
            raise ValueError('sealed mode requires separate --manifest and new --out')
        assets, manifest_digest = _read_index(args.manifest)
        if manifest_digest != approved_digest:
            raise ValueError('sealed manifest does not match KIASORT approval')
        for record in (*opened.values(), *assets.values()):
            if not _canonical_sha256(record.get('source_sha256')) or not _canonical_sha256(record.get('xyz_sha256')):
                raise ValueError('expected canonical lowercase SHA-256 digests in manifest')
        seen = {a['source_sha256'] for a in opened.values()}
        if opened.keys() & assets.keys() or any(a['source_sha256'] in seen for a in assets.values()):
            raise ValueError('opened asset in sealed manifest')
    else:
        if args.manifest or opened.keys() != REFERENCES.keys():
            raise ValueError('opened mode requires the fixed 16-recording manifest')
        require_approved(policy)
        assets = opened
    rows, archive_digest = _read_index(args.archive)
    if rows.keys() != assets.keys():
        raise ValueError('missing or extra recordings')
    predictions = {k: verify(rows[k], a) for k, a in assets.items()}
    replay_id(rows)
    digest = sha256(json.dumps({k: r['trains'] for k, r in rows.items()}, sort_keys=True).encode()).hexdigest()
    result = dict(mode=args.mode, kiasort_commit=PIN, trains_sha256=digest,
                  archive_sha256=archive_digest, manifest_sha256=manifest_digest,
                  receipts={k: {n: v for n, v in r.items() if n != 'trains'} for k, r in rows.items()})
    for key, trains in predictions.items():
        if not trains and rows[key]['trains']:
            result['receipts'][key]['cropped_out_units'] = len(rows[key]['trains'])
    if args.mode == 'sealed':
        result['ticks_15khz'] = predictions
    else:
        sys.path.insert(0, str(ROOT / 'scripts'))
        sys.path.insert(0, str(ROOT / 'src'))
        from paired_v5 import metrics  # autopsy_v4.score, including same-map 0.5 ms
        result['scores'] = {k: dict(metrics(reference(k), ts), reference_sha256=REFERENCES[k][1])
                            for k, ts in predictions.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--mode', choices=['opened', 'sealed'], default='opened')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        result = ingest(args)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(f'invalid KIASORT handoff: {exc}')
    path = args.out or ROOT / 'verification/opened_kiasort_v6.json'
    with path.open('x', encoding='utf-8') as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    print(path, result['trains_sha256'])


if __name__ == '__main__':
    main()
```
