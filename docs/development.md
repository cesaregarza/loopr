# Development

## Run the tests

From a checkout in a fresh virtual environment, install the development tools.

```bash
python -m pip install -e '.[dev,docs]'
python -m pytest -q
python -m doctest README.md docs/getting-started.md docs/recipes.md docs/when-to-use-loopr.md
python -m mkdocs build --strict
```

With uv, use `uv sync --extra dev --extra docs`. To preview the searchable
Material site locally, run `python -m mkdocs serve`. All pages also work as
Markdown in the repository. For GitHub Pages the static site is in `site/`
after the build. Previewing or building the site does not deploy it.

### GitHub Pages

Pull requests build and check the documentation. Deployment is manual.
Once the repository uses GitHub Actions as its Pages source, a maintainer
can run the Documentation workflow from `main` to publish an approved site.
A push, merge or pull request never triggers this deployment.

## Check the distributions

```bash
python -m build
python -m twine check --strict dist/*.whl dist/*.tar.gz
```

For Docker builds, run the test target or export the package artifacts.

```bash
docker build --target test .
docker buildx build --target artifacts --output type=local,dest=dist .
```

Buildx can emit provenance alongside the wheel and source distribution.
Keep the provenance with the build and pass only the distributions to
package tools. Test the wheel outside the checkout in a clean environment
with `loopr demo` and the [tournament walkthrough](getting-started.md#rank-a-tournament).
