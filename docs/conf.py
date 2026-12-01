import automl_sphinx_theme

from deepcave import author, copyright, name, version

options = {
    "copyright": copyright,
    "author": author,
    "version": version,
    "name": name,
    "html_theme_options": {
        "github_url": "",
        "footer_items": "templates/copyright.html",
    },
    "sphinx_gallery_conf": {
        "examples_dirs": "../examples",
        "ignore_pattern": ".*logs$|.*__pycache__$|.*_pending$",
    },
}

automl_sphinx_theme.set_options(globals(), options)
