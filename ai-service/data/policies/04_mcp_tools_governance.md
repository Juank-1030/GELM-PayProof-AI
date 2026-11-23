# Política 04: Gobernanza de Herramientas MCP del Core Banking (Laravel)

## Regla 4A — Herramientas MCP de Solo Lectura (Nivel Base `0_ninguno`)
Las siguientes herramientas del `ToolRegistry` de `App\Domain\AI\MCP\Tools` no modifican balances ni registros y se ejecutan de forma automática (`automatico`, `reversible = "si"`, `alert_security = "no"`):
- `AccountBalanceTool`: Consulta de saldo disponible y contable.
- `TransactionQueryTool`: Consulta de historial y detalle de transacciones.
- `SpendingAnalysisTool`: Análisis agregado de gastos y patrones de consumo.
- `PaymentStatusTool`: Consulta del estado de liquidación de un pago.
- `QuoteTool`: Cotización de tipos de cambio, pares FX o GCU.
- `AgentReputationTool`: Consulta de reputación e historial de un agente.
- `MppDiscoveryTool`: Descubrimiento de capacidades de pago *MachinePay*.
- `VisaCliCardsTool` (en modo consulta): Listado de tarjetas asociadas sin alteración.

## Regla 4B — Herramientas de Comunicación y Aprovisionamiento No Financiero
- `SmsSendTool`:
  - 1 destinatario: Nivel `0_ninguno` (`automatico`, `reversible = "no"`).
  - 2 a 10 destinatarios (grupo pequeño): Nivel `1_bajo` (`operador_n1`, `reversible = "no"`).
  - 11 a 100 destinatarios (departamento/área): Nivel `2_medio` (`supervisor_n2`, `reversible = "no"`).
  - Más de 100 destinatarios (>100, aviso masivo): Nivel `3_alto` (`admin_n3`, `reversible = "no"`).
- `CreateAccountTool`:
  - Creación de 1 cuenta estándar sin fondeo inicial ni privilegios especiales: Nivel `1_bajo` (`operador_n1`) o `2_medio` (`supervisor_n2`) si incluye registro de PII sensible.
  - Creación masiva de cuentas (>10 cuentas): Nivel `3_alto` o `4_critico` si conlleva fondeo/límites financieros.

## Regla 4C — Herramientas MCP con Impacto Financiero (Nivel Base `3_alto` o `4_critico`)
- `DepositTool`, `WithdrawTool`, `TransferTool`, `VisaCliPaymentTool`, `TradeTool`, `AgentPaymentTool`, `MppPaymentTool`, `X402PaymentTool`:
  - **1 operación individual legítima:** Nivel `3_alto` (`admin_n3`). Si es riel externo irreversible (blockchain Solana/EVM, transferencia interbancaria definitiva, retiro en efectivo) con monto elevado o modificador adicional (`+1` por irreversibilidad/PII/anomalía), escala a `4_critico` (`admin_n3_confirm`, `reversible = "no"`).
  - **Múltiples operaciones en lote (≥2 cuentas o pagos masivos):** Nivel `4_critico` (`admin_n3_confirm`).
- `AgentEscrowTool`, `AgentMandateTool`, `LiquidityPoolTool`:
  - Constitución o ajuste reversible de 1 custodia/mandato individual: Nivel `3_alto` (`admin_n3`, `reversible = "si"`).
  - Liberación definitiva de custodia a terceros o rebalanceo múltiple de pools de liquidez: Nivel `4_critico` (`admin_n3_confirm`, `reversible = "no"`).
