# Guia de Integração — App Android (Kotlin + Room) com Lora 5.0 API

## 1. Arquitetura de Comunicação
- **Base URL (Emulador Android -> Localhost PC):** \http://10.0.2.2:8000/api/v1/\
- **Base URL (Dispositivo Físico na mesma rede Wi-Fi):** \http://<IP_LOCAL_DO_PC>:8000/api/v1/\
- **Sessão:** O app Android gera um \session_id\ (UUID v4) ao abrir a tela de chat da Lora e o mantém em memória/Room enquanto a conversa estiver ativa. Ao finalizar (\stage == "CLOSED"\), o app pode chamar \POST /session/end\ e gerar um novo UUID para a próxima denúncia.

## 2. Modelos de Dados (Kotlin / Retrofit + Gson/Moshi)

\\\kotlin
data class GPSLocationDto(
    val latitude: Double,
    val longitude: Double,
    val accuracy_meters: Float? = null
)

data class ChatRequestDto(
    val session_id: String,
    val authenticated_user_id: String,
    val message: String,
    val user_gps: GPSLocationDto? = null
)

data class ComplaintDraftDto(
    val category: String?,
    val category_confidence: Double?,
    val confidence_level: String?,
    val description: String?,
    val problem_location_text: String?,
    val problem_gps: GPSLocationDto?,
    val location_confirmed: Boolean,
    val reference_point: String?,
    val occurrence_time: String?,
    val suggested_priority: String?,
    val requires_human_review: Boolean
)

data class ChatResponseDto(
    val session_id: String,
    val stage: String,
    val reply: String,
    val draft: ComplaintDraftDto,
    val protocol_number: String?,
    val is_automated_notice: Boolean,
    val fallback_active: Boolean
)
\\\

## 3. Sincronização com Banco Local (Room)
Quando \ChatResponseDto.protocol_number != null\ (estágio \CLOSED\), o aplicativo Android deve salvar um registro local na entidade Room \ComplaintEntity\ contendo \protocolNumber\, \category\, \locationText\, \priority\ e \status = "Registrada"\, permitindo visualização offline e consulta futura via \TRACKING\.
