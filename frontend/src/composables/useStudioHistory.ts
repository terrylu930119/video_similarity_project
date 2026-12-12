import { nextTick, onUnmounted, watch } from 'vue'
import type { NavTab } from '@/types/api'
import { useWorkspace } from './useWorkspace'

type Page = {
  tab: NavTab | 'new'
  job?: string
  view?: 'list' | 'inspect' | null
  result?: string | null
}

export function useStudioHistory() {
  const ws = useWorkspace()
  let restoring = false
  let sequence = 0

  function current(): Page {
    if (ws.activeTab.value !== 'workspace') return { tab: ws.activeTab.value }
    if (ws.showBuilder.value) return { tab: 'new' }
    const view = ws.resultView.value
    return {
      tab: 'workspace',
      job: ws.activeJob.value?.id,
      view,
      result: view === 'inspect' ? ws.selectedResultId.value : null,
    }
  }

  function record(page: Page, replace = false) {
    const previous = history.state?.studio
    if (JSON.stringify(previous) === JSON.stringify(page)) return
    if (replace) history.replaceState({ studio: page }, '')
    else history.pushState({ studio: page }, '')
  }

  async function restore(page: Page) {
    const token = ++sequence
    restoring = true
    try {
      if (page.tab === 'workspace' && page.job && ws.activeJob.value?.id !== page.job) {
        await ws.openJob(page.job, true)
      }
      if (token !== sequence) return
      if (page.tab === 'workspace') {
        if (page.result) ws.selectedResultId.value = page.result
        ws.resultView.value = page.view ?? null
      }
      ws.builderOpen.value = page.tab === 'new'
      ws.activeTab.value = page.tab === 'new' ? 'workspace' : page.tab
    } catch {
      if (token === sequence) ws.activeTab.value = 'history'
    } finally {
      await nextTick()
      if (token === sequence) {
        restoring = false
        record(current(), true)
      }
    }
  }

  function pop(event: PopStateEvent) {
    if (event.state?.studio) void restore(event.state.studio)
  }
  window.addEventListener('popstate', pop)
  onUnmounted(() => window.removeEventListener('popstate', pop))
  if (history.state?.studio) void restore(history.state.studio)
  else record(current(), true)
  watch(current, (page) => {
    if (!restoring) record(page)
  })
}
