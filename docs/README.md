# Building Documentation

We use [Sphinx](https://www.sphinx-doc.org/en/master/) with the [Book Theme](https://sphinx-book-theme.readthedocs.io/en/stable/) for maintaining and generating our documentation.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) before continuing.
Run the build commands below from the repository root. The Isaac Lab CLI runs
Sphinx in the repository's `.venv` with the `dev` extra, syncing documentation
dependencies into that environment. The project selects Python 3.12.

## Current-Version Documentation

This section describes how to build the documentation for the current version of the project.

```bash
uv run --extra dev isaaclab --docs
```

Open `docs/_build/current/index.html` in a browser after the build completes.

## Multi-Version Documentation

This section describes how to build the multi-version documentation, which includes previous tags and the main branch.

```bash
uv run --extra dev isaaclab --docs_multi
```

This build requires the Git tags for the versions to include. It checks for
`main/index.html` by default; set `DOCS_DEFAULT_REF` to another built ref
if needed. Open `docs/_build/index.html` in a browser after the build completes.

The release documentation is built from `v3.1.0`, not the mutable
`release/3.1.0` branch. The multi-version build requires that tag and writes
redirects from the earlier `/release/3.1.0/` URLs to matching `/v3.1.0/` pages,
preserving query strings and anchors. The release branch remains available in Git.

Merge the 3.1.0 documentation cutover only after the tag exists. Then manually
dispatch the Docs workflow from `main`, or wait for the nightly deployment;
pushing a tag does not deploy documentation. Verify the version selector and
legacy URLs in the deployed site.
