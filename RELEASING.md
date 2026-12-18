# Releasing

1. Raise `version` in `blender_manifest.toml` and add its entry to
   `CHANGELOG.md`. Versions follow [semantic versioning](https://semver.org):
   `MAJOR.MINOR.PATCH`.
   - **PATCH** (0.1.1): bug fixes, wording, website and documentation.
   - **MINOR** (0.2.0): new features and any change to the remeshing engine
     (the QuadWild step, how the input is prepared for it or how its output is
     built). Reset PATCH to 0.
   - **MAJOR** (1.0.0): a change that breaks existing use (a removed or renamed
     setting, a new minimum Blender version). Reset MINOR and PATCH to 0.
2. On GitHub, open **Actions → Release → Run workflow**.

It builds and tests on all three systems, then publishes the release with its
zips and notes, draws the next website picture and updates the website. If any
step before publishing fails, nothing is released. The website is in `site/`
and needs **Settings → Pages → Source: GitHub Actions** once.
