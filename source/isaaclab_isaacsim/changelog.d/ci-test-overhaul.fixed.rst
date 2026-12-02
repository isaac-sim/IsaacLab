* Fixed Kit crashing at startup when a test module is collected with a pytest marker or keyword selection such
  as ``-m "not nightly"``: the launcher now drops every pytest ``-m``/``-k`` selection from the arguments it passes
  to Kit instead of only those naming a known marker.
