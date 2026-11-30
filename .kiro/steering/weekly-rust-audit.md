---
inclusion: manual
---

# Auditoría semanal de la librería Rust

Objetivo: detectar problemas de calidad, compatibilidad y seguridad, y reportarlos como issues en GitHub sin duplicar los existentes.

## Chequeos (en orden)

1. `cargo fmt --check`
2. `cargo clippy --all-targets --all-features -- -D warnings` (toolchain stable)
3. `cargo test --all-features` (toolchain stable)
4. `cargo +MSRV check --all-targets`, donde MSRV es el `rust-version` de `Cargo.toml` (actualmente 1.89)
5. `cargo audit` (vulnerabilidades en dependencias)
6. `cargo outdated --root-deps-only` (dependencias desactualizadas)

## Reglas

- Ejecuta cada comando solo, sin pipes (`|`), `;`, `&&`, redirecciones ni `echo`. Si la salida es larga, léela completa y resúmela tú. El shell solo auto-aprueba comandos simples.
- No modifiques código ni hagas commits. Solo lees, ejecutas chequeos y creas issues.
- Antes de crear un issue, ejecuta `gh issue list --state open --limit 100` y no abras uno si ya existe uno equivalente.
- Un issue por problema (agrupa los warnings de un mismo tipo). Título con prefijo `[audit]`.
- Cada issue incluye: comando ejecutado, salida relevante, archivo y línea si aplica, y una sugerencia de arreglo.
- Usa `gh issue create --title ... --body ...` con la etiqueta `kiro-audit` si existe.
- Si todo pasa, no crees nada y termina con un resumen de una línea por chequeo.
- Termina siempre con un resumen: chequeos ejecutados, resultado y URLs de issues creados.

## Sugerencias de mejora (`kiro-suggestion`)

Además de los errores o vulnerabilidades detectados por las herramientas automáticas, genera **exactamente 2 issues nuevos** por ejecución con la etiqueta `kiro-suggestion`:

- **No duplicar:** Revisa antes `gh issue list --label kiro-suggestion --state all` para descartar temas ya sugeridos, abiertos o rechazados.
- **Criterios de análisis:** Prioriza mejoras concretas sobre el código real del repositorio (no consejos genéricos):
  1. **Patrones idiomáticos de Rust:** uso de `From`/`TryFrom`, `Cow`, iteradores frente a asignaciones innecesarias, `#[non_exhaustive]`, tipado fuerte (*newtype pattern*) o eliminación de `.unwrap()`/`.expect()` en rutas críticas.
  2. **Diseño y arquitectura:** desacoplamiento de módulos, visibilidad (`pub(crate)`), límites claros entre lógica de dominio e I/O.
  3. **Prácticas del ecosistema Rust:** mejoras en `Cargo.toml` (lints de `[lints.rust]` / `[lints.clippy]`, features opcionales), documentación (`cargo doc`, ejemplos ejecutables) o testing (tests de propiedad, integración o benchmarks).
- **Estructura obligatoria de cada issue:**
  - **Contexto:** archivo(s) y líneas concretas del repositorio analizado.
  - **Propuesta:** cambio sugerido con un fragmento de código Rust ilustrativo.
  - **Impacto:** por qué mejora mantenibilidad, seguridad, rendimiento o ergonomía.
