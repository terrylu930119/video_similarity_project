import { onMounted, onUnmounted, ref } from 'vue'
import { api } from '@/services/api'
import type { SystemTelemetry } from '@/types/api'

const telemetry = ref<SystemTelemetry | null>(null)
let timer: number | null = null
let subscribers = 0

async function refreshTelemetry() {
  try {
    telemetry.value = await api.getTelemetry()
  } catch {
    // ignore transient poll errors
  }
}

export function useTelemetry() {
  onMounted(() => {
    subscribers++
    if (subscribers === 1) {
      refreshTelemetry()
      timer = window.setInterval(refreshTelemetry, 4000)
    }
  })

  onUnmounted(() => {
    subscribers = Math.max(0, subscribers - 1)
    if (subscribers === 0 && timer !== null) {
      clearInterval(timer)
      timer = null
    }
  })

  return { telemetry, refreshTelemetry }
}
