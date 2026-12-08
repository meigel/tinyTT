# Backend and utilities

The backend facade, truncation rules, line search, autograd helpers, errors, FEM building blocks and exponential sums.

## `tinytt.backend`

`import tinytt.backend as tn` returns the module `tinytt._backend` itself (a
`sys.modules` alias, not a copy), so its members are documented under that
name.

::: tinytt._backend
    options:
      show_root_heading: false

::: tinytt.truncation

## `tinytt.linesearch`

`tinytt.linesearch` is a `sys.modules` alias of `tinytt._linesearch`.

::: tinytt._linesearch
    options:
      show_root_heading: false

::: tinytt.grad

::: tinytt.errors

::: tinytt.fem

::: tinytt.expsum
