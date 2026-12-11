import { ref, watchEffect } from 'vue'
import type { ThemeMode } from '@/types/api'

const STORAGE_KEY = 'vsim_theme_mode'
const themeMode = ref<ThemeMode>((localStorage.getItem(STORAGE_KEY) as ThemeMode) || 'dark')

function resolveTheme(mode: ThemeMode): 'dark' | 'light' {
  if (mode === 'system') {
    return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
  }
  return mode
}

export function useTheme() {
  watchEffect(() => {
    const resolved = resolveTheme(themeMode.value)
    document.documentElement.setAttribute('data-theme', resolved)
    localStorage.setItem(STORAGE_KEY, themeMode.value)
  })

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
