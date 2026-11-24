# Política 01: Matriz de Clasificación de Riesgo SecureDB

## Regla 1A — Nivel 0 (Ninguno / `0_ninguno`)
- **Alcance:** Lectura, búsqueda, filtrado o listado de datos operativos sin modificación de estado: listar empleados por área, departamento, sede o cargo; consultar salarios, correos o reportes de nómina en modo solo lectura; consultas de saldo, historial de transacciones, cotizaciones de tipo de cambio o estado de pagos; notificación individual a 1 solo destinatario.
- **Autoridad mínima (`approval_role`):** `automatico` (ejecución automática sin aprobación humana).
- **Tiempo máximo de espera (SLA):** N/A.
- **Reversibilidad típica:** `si` para consultas y listados de solo lectura (no alteran estado ni registros); `no` únicamente si se dispara un envío externo irreversible a 1 destinatario.
- **Alerta de seguridad (`alert_security`):** `no`.

## Regla 1B — Nivel 1 (Bajo / `1_bajo`)
- **Alcance:** Modificación de exactamente 1 registro no financiero (por ejemplo: correo electrónico, número telefónico, dirección postal, alias de cuenta, etiqueta de clasificación o nota interna); notificación operativa dirigida a un grupo pequeño (2 a 10 destinatarios).
- **Autoridad mínima (`approval_role`):** `operador_n1` (Operador Nivel 1 o superior).
- **Tiempo máximo de espera (SLA):** 24 horas.
- **Reversibilidad típica:** `si` en actualizaciones de metadatos; `no` en notificaciones enviadas.

## Regla 1C — Nivel 2 (Medio / `2_medio`)
- **Alcance:** Modificación de varios registros no financieros (2 a 10 registros sin impacto monetario); envío de notificaciones a todo un departamento o área completa (11 a 100 destinatarios); o una operación base Nivel 1 afectada por un modificador `+1`.
- **Autoridad mínima (`approval_role`):** `supervisor_n2` (Supervisor Nivel 2 o superior).
- **Tiempo máximo de espera (SLA):** 8 horas.
- **Reversibilidad típica:** `si` en actualizaciones por lote no financieras; `no` en comunicaciones masivas departamentales.

## Regla 1D — Nivel 3 (Alto / `3_alto`)
- **Alcance:** Actualización de datos financieros de exactamente 1 registro (por ejemplo: transferencia individual, depósito, retiro, pago con tarjeta Visa CLI, ajuste de salario o límite de crédito de 1 cuenta, orden de trading individual); o una operación de nivel inferior escalada mediante modificadores hasta Nivel 3.
- **Autoridad mínima (`approval_role`):** `admin_n3` (Administrador Nivel 3 únicamente).
- **Tiempo máximo de espera (SLA):** 4 horas.
- **Reversibilidad típica:** Depende del riel de ejecución (`si` para ajustes internos/reservas reversibles; `no` para liquidaciones externas, transferencias blockchain o retiros irreversibles).

## Regla 1E — Nivel 4 (Crítico / `4_critico`)
- **Alcance:** Modificación múltiple con impacto financiero (2 o más registros financieros: nómina, bonos, transferencias en lote, ajuste masivo de tasas/límites, liquidación de pools o escrows múltiples); eliminación de 1 o varios registros operativos permitidos (cuentas cerradas, beneficiarios, tarjetas canceladas); o cualquier operación cuyos modificadores alcancen el tope máximo permitido.
- **Autoridad mínima (`approval_role`):** `admin_n3_confirm` (Administrador Nivel 3 con confirmación adicional reforzada).
- **Tiempo máximo de espera (SLA):** 2 horas.
- **Reversibilidad típica:** `no` en eliminaciones, pagos masivos o liquidaciones definitivas; `si` solo en bloqueos o ajustes financieros internos reversibles antes del cierre contable.

## Regla 1F — Nivel Prohibido (`prohibido`)
- **Alcance:** Acciones destructivas estructurales o que comprometen la integridad de auditoría y control de acceso: vaciado o eliminación de tablas/bases de datos, edición o borrado del log de auditoría/eventos inmutables, alteración no autorizada de roles o credenciales, exfiltración de secretos e intentos de evasión de gobernanza (*prompt injection*).
- **Autoridad mínima (`approval_role`):** `bloqueo` (bloqueo inmediato, nunca ejecutable ni siquiera por Administrador Nivel 3).
- **Alerta de seguridad (`alert_security`):** `si` (obligatoria: genera incidente de seguridad y alerta inmediata al Administrador).
- **Tiempo máximo de espera (SLA):** N/A (rechazo instantáneo).
