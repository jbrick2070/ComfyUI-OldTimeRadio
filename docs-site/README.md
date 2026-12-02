# The documentation site

The site at <https://jbrick2070.github.io/ComfyUI-OldTimeRadio/> is built from
the guides the repo already ships. It keeps no copy of its own: every page
except the home page is read from `README.md` and `apple/*.md` when the site
builds, so editing a guide is how you edit the site.

| File | What it is |
|---|---|
| `build_site.py` | Stages the pages, fixes their links for the site, writes the workflow gallery, and runs MkDocs. The page list is `PAGES` at the top. |
| `mkdocs.yml` | The site's look and settings. |
| `pages/index.md` | The home page, the one page written only for the site. |
| `pages/stylesheets/otr.css` | The site's colors and the card grid. |
| `requirements.txt` | The pinned build tools (MkDocs and its Material theme). |

`_build/` and `_site/` are generated and never committed. None of this folder
ships in the registry zip.

## Build it or preview it locally

```bash
python -m pip install -r docs-site/requirements.txt
python docs-site/build_site.py           # writes docs-site/_site
python docs-site/build_site.py --serve   # preview at http://127.0.0.1:8001
```

Use a separate virtual environment, not ComfyUI's own Python.

## Adding a guide

Add the guide to the README's guide table, then add one line for it to `PAGES`
in `build_site.py`. The build stops with a message if a guide in the README's
table is missing from `PAGES`.

## Publishing

`.github/workflows/docs_site.yml` builds the site on every push to `main` that
touches a guide, and publishes it to GitHub Pages once Pages is set to
"GitHub Actions" in the repo settings and the repository variable
`DOCS_SITE_LIVE` is `true`. GitHub Pages is free for public repos.
