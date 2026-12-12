import { ref, watchEffect } from 'vue'
import type { ThemeMode } from '@/types/api'

const STORAGE_KEY = 'vsim_theme_mode'
const themeMode = ref<ThemeMode>((localStorage.getItem(STORAGE_KEY) as ThemeMode) || 'system')

const system = window.matchMedia('(prefers-color-scheme: light)')
const prefersLight = ref(system.matches)
system.addEventListener('change', (event) => {
  prefersLight.value = event.matches
})

watchEffect(() => {
  const choice = themeMode.value
  document.documentElement.dataset.theme = choice === 'system' ? (prefersLight.value ? 'light' : 'dark') : choice
  localStorage.setItem(STORAGE_KEY, choice)
})

export function useTheme() {
  function cycleTheme() {
    const order: ThemeMode[] = ['dark', 'light', 'system']
    const idx = order.indexOf(themeMode.value)
    themeMode.value = order[(idx + 1) % order.length]
  }

  function setTheme(m: ThemeMode) {
    themeMode.value = m
  }

  return { themeMode, cycleTheme, setTheme }
}
