#!/bin/bash
# Script: test_clasificador.sh (Mejorado)
# Objetivo: Probar el clasificador TinyBERT con latencia y accuracy
# Uso: bash test_clasificador.sh --dataset 2334
#      bash test_clasificador.sh --dataset 390

set -e

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

API="http://localhost:8000/predict"
HEADERS=(-H "Content-Type: application/json")
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
DATA_DIR="$PROJECT_ROOT/training/data"
RESULTS_DIR="$PROJECT_ROOT/inference/results"

# Crear directorio de resultados si no existe
mkdir -p "$RESULTS_DIR"

# Archivo de resultados con timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_FILE="$RESULTS_DIR/test_results_${DATASET}_${TIMESTAMP}.txt"

# Colores
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# ==============================================================================
# VALIDACIÓN DE PARÁMETROS
# ==============================================================================

if [[ $# -eq 0 ]]; then
    echo -e "${RED}Error: Se requiere parámetro --dataset${NC}"
    echo "Uso: bash test_clasificador.sh --dataset 2334"
    echo "     bash test_clasificador.sh --dataset 390"
    exit 1
fi

if [[ "$1" != "--dataset" ]]; then
    echo -e "${RED}Error: Parámetro inválido. Use: --dataset 2334 o --dataset 390${NC}"
    exit 1
fi

DATASET="$2"

if [[ "$DATASET" != "2334" && "$DATASET" != "390" ]]; then
    echo -e "${RED}Error: Dataset debe ser 2334 o 390${NC}"
    exit 1
fi

# Seleccionar archivo CSV
if [[ "$DATASET" == "2334" ]]; then
    CSV_FILE="$DATA_DIR/dataset_sara_intents_naturales.csv"
    DATASET_NAME="Production (2334 documents, 10 classes)"
else
    CSV_FILE="$DATA_DIR/intencion_dataset_tinybert.csv"
    DATASET_NAME="Development (390 documents, 13 classes)"
fi

# Verificar que el archivo existe
if [[ ! -f "$CSV_FILE" ]]; then
    echo -e "${RED}Error: Archivo no encontrado: $CSV_FILE${NC}"
    exit 1
fi

# ==============================================================================
# FUNCIONES
# ==============================================================================

# Extrae 2 ejemplos por clase del CSV
extract_samples() {
    local csv="$1"
    local samples=2
    
    # Usar awk para agrupar por clase y obtener N muestras
    awk -F',' -v samples="$samples" '
    NR == 1 { next }  # Skip header
    {
        text = $1
        label = $2
        gsub(/^"/, "", text)
        gsub(/"$/, "", text)
        gsub(/^"/, "", label)
        gsub(/"$/, "", label)
        
        classes[label]++
        if (classes[label] <= samples) {
            print text "|" label
        }
    }
    ' "$csv"
}

# Calcula latencia en ms usando time
measure_latency() {
    local text="$1"
    local start_time=$(date +%s%N)
    
    local response=$(curl -s -X POST "$API" "${HEADERS[@]}" -d "{\"text\": \"$text\"}")
    
    local end_time=$(date +%s%N)
    local latency_ns=$((end_time - start_time))
    local latency_ms=$((latency_ns / 1000000))
    
    echo "$response|$latency_ms"
}

# Extrae la predicción del JSON
extract_prediction() {
    local json="$1"
    if command -v jq >/dev/null 2>&1; then
        echo "$json" | jq -r '.prediction // "ERROR"' 2>/dev/null | sed 's/^[[:space:]]*//;s/[[:space:]]*$//'
    else
        # Fallback sin jq (búsqueda simple)
        local pred=$(echo "$json" | grep -o '"prediction":"[^"]*"' | cut -d'"' -f4 | head -1)
        echo "$pred" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//'
    fi
}

# Función para loguear en archivo y stdout
log_output() {
    echo -e "$1" | tee -a "$RESULTS_FILE"
}

# Función para limpiar whitespace (trim)
trim() {
    local var="$1"
    var="${var#"${var%%[![:space:]]*}"}"   # Remove leading whitespace
    var="${var%"${var##*[![:space:]]}"}"   # Remove trailing whitespace
    echo "$var"
}

# ==============================================================================
# MAIN
# ==============================================================================

# Inicializar archivo de resultados con header
{
    echo "════════════════════════════════════════════════════════════════"
    echo "TinyBERT Intent Classifier - Test Results"
    echo "════════════════════════════════════════════════════════════════"
    echo ""
    echo "Dataset: $DATASET_NAME"
    echo "CSV File: $CSV_FILE"
    echo "Date: $(date)"
    echo "Time: $(date +%H:%M:%S)"
    echo ""
} > "$RESULTS_FILE"

log_output "${BLUE}╔════════════════════════════════════════════════════════════════╗${NC}"
log_output "${BLUE}║         TinyBERT Intent Classifier - Test Suite                 ║${NC}"
log_output "${BLUE}║                      Dataset: $DATASET_NAME                    ║${NC}"
log_output "${BLUE}╚════════════════════════════════════════════════════════════════╝${NC}\n"

# Verificar que la API está disponible
echo -e "${YELLOW}Verificando disponibilidad de la API...${NC}"
if ! curl -s "$API" >/dev/null 2>&1; then
    log_output "${RED}✗ Error: API no disponible en $API${NC}"
    log_output "Asegúrate de ejecutar: python app.py"
    exit 1
fi
log_output "${GREEN}✓ API disponible${NC}\n"

# Extraer muestras
echo -e "${YELLOW}Extrayendo 2 ejemplos por clase del dataset...${NC}"
mapfile -t SAMPLES < <(extract_samples "$CSV_FILE")
TOTAL_SAMPLES=${#SAMPLES[@]}
log_output "${GREEN}✓ Se extranjeron $TOTAL_SAMPLES ejemplos${NC}\n"

# Arrays para almacenar resultados
declare -a LATENCIES
declare -a PREDICTIONS
declare -a EXPECTED
declare -a MATCHES
CORRECT=0
INCORRECT=0

# ==============================================================================
# EJECUCIÓN DE TESTS
# ==============================================================================

echo -e "${BLUE}═══════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}EJECUTANDO TESTS${NC}"
echo -e "${BLUE}═══════════════════════════════════════════════════════════════${NC}\n"
log_output "${BLUE}═══════════════════════════════════════════════════════════════${NC}"
log_output "${BLUE}EJECUTANDO TESTS${NC}"
log_output "${BLUE}═══════════════════════════════════════════════════════════════${NC}\n"

for i in "${!SAMPLES[@]}"; do
    IFS='|' read -r text expected_label <<< "${SAMPLES[$i]}"
    
    # Limpiar espacios
    text=$(trim "$text")
    expected_label=$(trim "$expected_label")
    
    # Número del test
    test_num=$((i + 1))
    
    log_output "${CYAN}Test $test_num/$TOTAL_SAMPLES${NC}"
    log_output "  Texto: ${text:0:60}..."
    log_output "  Esperado: ${YELLOW}$expected_label${NC}"
    
    # Medir latencia y obtener respuesta
    response_and_latency=$(measure_latency "$text")
    response="${response_and_latency%|*}"
    latency="${response_and_latency##*|}"
    
    # Extraer predicción y limpiar
    prediction=$(trim "$(extract_prediction "$response")")
    expected_label_clean=$(trim "$expected_label")
    
    # Comparar
    if [[ "$prediction" == "$expected_label_clean" ]]; then
        match="✓ CORRECTO"
        color="$GREEN"
        CORRECT=$((CORRECT + 1))
        MATCHES[$i]=1
    else
        match="✗ INCORRECTO"
        color="$RED"
        INCORRECT=$((INCORRECT + 1))
        MATCHES[$i]=0
    fi
    
    # Almacenar resultados (sin trim para debug)
    LATENCIES[$i]=$latency
    PREDICTIONS[$i]="$prediction"
    EXPECTED[$i]="$expected_label_clean"
    
    log_output "  Predicción: ${color}$prediction${NC}"
    log_output "  Latencia: ${CYAN}${latency}ms${NC}"
    log_output "  Resultado: ${color}$match${NC}\n"
done

echo -e "${BLUE}═══════════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}RESUMEN DE RESULTADOS${NC}"
echo -e "${BLUE}═══════════════════════════════════════════════════════════════${NC}\n"

# Calcular estadísticas de latencia
min_latency=${LATENCIES[0]}
max_latency=${LATENCIES[0]}
total_latency=0

for latency in "${LATENCIES[@]}"; do
    total_latency=$((total_latency + latency))
    if [[ $latency -lt $min_latency ]]; then
        min_latency=$latency
    fi
    if [[ $latency -gt $max_latency ]]; then
        max_latency=$latency
    fi
done

avg_latency=$((total_latency / TOTAL_SAMPLES))

# Calcular accuracy
accuracy=$((CORRECT * 100 / TOTAL_SAMPLES))

# Mostrar resultados
log_output "${YELLOW}Precisión (Accuracy):${NC}"
log_output "  ${GREEN}Correctas: $CORRECT${NC}"
log_output "  ${RED}Incorrectas: $INCORRECT${NC}"
log_output "  ${CYAN}Total: $TOTAL_SAMPLES${NC}"
log_output "  ${BLUE}Accuracy: ${accuracy}%${NC}\n"

log_output "${YELLOW}Latencia (ms):${NC}"
log_output "  ${CYAN}Mínima: ${min_latency}ms${NC}"
log_output "  ${CYAN}Máxima: ${max_latency}ms${NC}"
log_output "  ${CYAN}Promedio: ${avg_latency}ms${NC}\n"

# Mostrar predicciones incorrectas (si las hay)
if [[ $INCORRECT -gt 0 ]]; then
    log_output "${RED}═══════════════════════════════════════════════════════════════${NC}"
    log_output "${RED}PREDICCIONES INCORRECTAS${NC}"
    log_output "${RED}═══════════════════════════════════════════════════════════════${NC}\n"
    
    for i in "${!MATCHES[@]}"; do
        if [[ ${MATCHES[$i]} -eq 0 ]]; then
            log_output "${RED}✗ Test $((i + 1))${NC}"
            log_output "  Esperado: ${YELLOW}${EXPECTED[$i]}${NC}"
            log_output "  Predicho: ${RED}${PREDICTIONS[$i]}${NC}\n"
        fi
    done
fi

# ==============================================================================
# RESUMEN FINAL
# ==============================================================================

echo -e "${BLUE}═══════════════════════════════════════════════════════════════${NC}"

if [[ $accuracy -ge 90 ]]; then
    log_output "${GREEN}✓ TEST EXITOSO - Accuracy ≥ 90%${NC}"
    log_output "\nResultados guardados en: $RESULTS_FILE"
    exit 0
elif [[ $accuracy -ge 80 ]]; then
    log_output "${YELLOW}⚠ TEST PARCIAL - Accuracy ≥ 80%${NC}"
    log_output "\nResultados guardados en: $RESULTS_FILE"
    exit 0
else
    log_output "${RED}✗ TEST FALLIDO - Accuracy < 80%${NC}"
    log_output "\nResultados guardados en: $RESULTS_FILE"
    exit 1
fi
