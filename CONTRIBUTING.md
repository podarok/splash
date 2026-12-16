# Contributing

This is a working fork of Splash. Changes land on `ec/*` branches and are
reviewed and merged by the fork's owner.

There are no structural limits on contributions here: no engine line budget,
no layer or naming policy, no rules on comments. The gates are the ones that
catch broken code: the build, the native and Python tests
(`make check-source check-native-cpu`, the Python modules a change touches),
and the real-model checks a change needs ([Validate](docs/validate.md)).

[The documentation](docs/README.md) covers building from source, configuration,
the API, the models Splash loads, its internals and the test suite.
