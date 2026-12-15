# Releasing

1. Raise `version` in `blender_manifest.toml` and add its entry to
   `CHANGELOG.md`.
2. On GitHub, open **Actions → Release → Run workflow**.

It builds and tests on all three systems, then publishes the release with its
zips and notes, draws the next website picture and updates the website. If any
step before publishing fails, nothing is released. The website is in `site/`
and needs **Settings → Pages → Source: GitHub Actions** once.
