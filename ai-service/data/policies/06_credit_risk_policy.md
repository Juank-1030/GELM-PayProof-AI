# Política 06: Evaluación de Riesgo Crediticio y Aprobación Preliminar

Esta normativa rige el modelo de decisión crediticia (`CreditRiskMLP` en PyTorch) y las actividades de riesgo del Core Bancario (`CalculateCreditScoreActivity`, `CalculateDebtRatiosActivity`, `EvaluateLoanAffordabilityActivity` y `CreditRiskWorkflow`).

## Regla 6A — Escala de Puntaje Crediticio (`CalculateCreditScoreActivity`)
El puntaje crediticio se calcula en el rango **300 a 850** ponderando cinco factores:
- **Historial de pagos puntuales:** $35\%$ del peso total.
- **Utilización de crédito:** $30\%$ del peso total (óptimo $< 30\%$; crítico $\ge 70\%$).
- **Antigüedad del historial crediticio:** $15\%$ del peso total.
- **Mezcla crediticia (*credit mix*):** $10\%$ del peso total.
- **Créditos recientes (últimos 3 meses):** $10\%$ del peso total (penalización progresiva a partir de 2 o más aperturas recientes).

### Tasas de Interés Referenciales por Banda de Puntaje
- **$\ge 750$ (Excelente):** $3\%$ APR.
- **$700 \text{ a } 749$ (Bueno):** $4\%$ APR.
- **$650 \text{ a } 699$ (Aceptable):** $5\%$ APR.
- **$600 \text{ a } 649$ (Moderado / Revisión):** $7\%$ APR.
- **$< 600$ (Alto riesgo):** $10\%$ APR (requiere garantías adicionales o rechazo automático).

## Regla 6B — Capacidad de Pago y Ratio Deuda/Ingreso (`CalculateDebtRatiosActivity`, `EvaluateLoanAffordabilityActivity`)
- **Regla de asequibilidad de cuota (`affordability_ratio`):** La cuota mensual estimada del nuevo préstamo (`monthly_payment / monthly_income`) **no debe exceder el $28\%$** ($0.28$) del ingreso mensual comprobado.
- **Ratio deuda total sobre ingreso (`dti_ratio`):** La suma de deudas mensuales actuales más la nueva obligación no debe superar el **$40\%$** ($0.40$) para aprobación estándar; un DTI superior al **$45\%$** activa rechazo por sobreendeudamiento.

## Regla 6C — Requisitos Documentales y Umbral de Decisión de la Red Neuronal (`CreditRiskMLP`)
- **Verificación KYC obligatoria:** Ninguna solicitud de crédito puede ser aprobada sin verificación KYC activa (`kyc_verified = 1`).
- **Soportes de ingresos:** Los comprobantes de ingresos y extractos bancarios adjuntos son auditados por el módulo multimodal (`KevImage`). Cualquier alteración visual invalida la aprobación y dispara alerta de seguridad (`alert_security = "si"`).
- **Umbrales de probabilidad predicha ($\hat{y}$ con función Sigmoidal):**
  - $\hat{y} \ge 0.70$ con KYC verificado y sin alertas AML: **Pre-aprobación favorable** (pasa a flujo de formalización según monto y matriz SecureDB).
  - $0.45 \le \hat{y} < 0.70$: **Zona gris / Revisión manual** obligatoria por analista de riesgo o comité (Supervisor N2 / Administrador N3).
  - $\hat{y} < 0.45$: **Rechazo preliminar por alto riesgo de incumplimiento**, acompañado de explicación normativa generada por el Decoder con temperatura baja ($\tau \in [0.1, 0.2]$).
