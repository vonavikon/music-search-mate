"""Копии сторонних пакетов, которые сервис держит копией, а не зависимостью.

injection_reaction: vonavikon/injection-reaction (публичный репозиторий).
Сервис собирается без доступа к внешним репозиториям, поэтому код лежит
копией, а версия зафиксирована хешем. Обновляется скриптом
scripts/vendor_injection_reaction.sh, хеш копии держит
tests/test_injection_reaction.py."""
