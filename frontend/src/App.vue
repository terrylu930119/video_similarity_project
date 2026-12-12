<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  Activity,
  Film,
  AudioLines,
  FolderKanban,
  History,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  Sun,
  Monitor,
} from 'lucide-vue-next'
import { useTelemetry } from '@/composables/useTelemetry'
import { useTheme } from '@/composables/useTheme'
import { useWorkspace } from '@/composables/useWorkspace'
import CompareWorkspace from '@/views/CompareWorkspace.vue'
import HistoryView from '@/views/HistoryView.vue'
import MediaLibraryView from '@/views/MediaLibraryView.vue'
import SettingsView from '@/views/SettingsView.vue'

const ws = useWorkspace()
const { telemetry } = useTelemetry()
const { themeMode, cycleTheme } = useTheme()

const collapsed = ref<boolean | null>(null)
const isRailCollapsed = computed(
  () => collapsed.value ?? (ws.activeTab.value === 'workspace' && !!ws.selectedResult.value)
)
</script>

<template>
  <div class="app-shell">
    <aside class="nav-rail" :class="{ collapsed: isRailCollapsed }">
      <div class="rail-header">
        <div v-if="!isRailCollapsed" class="brand">
          <AudioLines :size="22" class="brand-mark" />
          <span>Similarity Studio</span>
        </div>
        <button class="btn btn-ghost btn-sm" :title="isRailCollapsed ? '展開側欄' : '收合側欄'" @click="collapsed = !isRailCollapsed">
          <PanelLeftOpen v-if="isRailCollapsed" :size="15" />
          <PanelLeftClose v-else :size="15" />
        </button>
      </div>

      <nav class="rail-nav">
        <button
          class="nav-item"
          :class="{ active: ws.activeTab.value === 'workspace' }"
          title="比對工作台" aria-label="比對工作台"
          @click="ws.activeTab.value = 'workspace'"
        >
          <FolderKanban :size="16" />
          <span v-if="!isRailCollapsed">比對工作台</span>
          <span v-if="!isRailCollapsed && ws.isRunning.value" class="live-dot" />
        </button>
        <button
          class="nav-item"
          :class="{ active: ws.activeTab.value === 'library' }"
          title="媒體庫" aria-label="媒體庫"
          @click="ws.activeTab.value = 'library'"
        >
          <Film :size="16" />
          <span v-if="!isRailCollapsed">媒體庫</span>
        </button>
        <button
          class="nav-item"
          :class="{ active: ws.activeTab.value === 'history' }"
          title="任務紀錄" aria-label="任務紀錄"
          @click="ws.activeTab.value = 'history'"
        >
          <History :size="16" />
          <span v-if="!isRailCollapsed">任務紀錄</span>
        </button>
        <button
          class="nav-item"
          :class="{ active: ws.activeTab.value === 'settings' }"
          title="來源與設定" aria-label="來源與設定"
          @click="ws.activeTab.value = 'settings'"
        >
          <Settings :size="16" />
          <span v-if="!isRailCollapsed">來源與設定</span>
        </button>
      </nav>

      <div class="rail-footer">
        <div v-if="telemetry && !isRailCollapsed" class="telemetry-card">
          <div class="tel-line">
            <Activity :size="12" />
            <span>{{ telemetry.gpu_available ? 'GPU 就緒' : 'CPU 模式' }}</span>
            <span class="mono">{{ telemetry.vram_allocated_mb }}MB</span>
          </div>
          <div class="tel-sub mono">RAM {{ telemetry.ram_process_mb }}MB · 快取 {{ telemetry.cache_size_mb }}MB</div>
        </div>

        <button class="nav-item" title="切換主題" @click="cycleTheme">
          <Moon v-if="themeMode === 'dark'" :size="15" />
          <Sun v-else-if="themeMode === 'light'" :size="15" />
          <Monitor v-else :size="15" />
          <span v-if="!isRailCollapsed">
            {{ themeMode === 'dark' ? '深色主題' : themeMode === 'light' ? '淺色主題' : '跟隨系統' }}
          </span>
        </button>
      </div>
    </aside>

    <main class="main-canvas">
      <CompareWorkspace v-if="ws.activeTab.value === 'workspace'" />
      <MediaLibraryView v-else-if="ws.activeTab.value === 'library'" />
      <HistoryView v-else-if="ws.activeTab.value === 'history'" />
      <SettingsView v-else />
    </main>
  </div>
</template>

<style scoped>
.app-shell {
  display: flex;
  width: 100vw;
  height: 100vh;
  overflow: hidden;
  background: var(--bg-app);
}

.nav-rail {
  width: var(--sidebar-width);
  min-width: var(--sidebar-width);
  height: 100%;
  background: var(--bg-sidebar);
  border-right: 1px solid var(--border-subtle);
  display: flex;
  flex-direction: column;
  padding: 8px;
  gap: 8px;
  transition: width var(--ease-ui), min-width var(--ease-ui);
}

.nav-rail.collapsed {
  width: 56px;
  min-width: 56px;
}

.rail-header {
  height: 52px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 4px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
  font-size: 13.5px;
  letter-spacing: -0.01em;
}

.brand-mark { color: var(--track-ref); }

.rail-nav {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.nav-item {
  height: 42px;
  padding: 0 10px;
  border-radius: var(--radius-sm);
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--text-secondary);
  font-size: 13px;
  font-weight: 500;
  transition: background var(--ease-ui), color var(--ease-ui);
}

.nav-item:hover {
  background: var(--bg-hover);
  color: var(--text-primary);
}

.nav-item.active {
  background: var(--accent-soft);
  color: var(--text-primary);
}

.live-dot {
  margin-left: auto;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--status-success);
}

.rail-footer {
  display: flex;
  flex-direction: column;
  gap: 6px;
  border-top: 1px solid var(--border-subtle);
  padding-top: 8px;
}

.telemetry-card {
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.tel-line {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--text-secondary);
}

.tel-line > span:last-child {
  margin-left: auto;
  color: var(--text-primary);
}

.tel-sub {
  font-size: 10.5px;
  color: var(--text-muted);
}

.main-canvas {
  flex: 1;
  min-width: 0;
  height: 100%;
  overflow: hidden;
}
@media(max-width: 820px) {
  .app-shell { flex-direction: column; }
  .app-shell .nav-rail { transition:none; min-width:100%; flex-direction: row; width: 100%; height: auto; padding: 4px; gap: 0; border-bottom: 1px solid var(--border-strong); }
  .rail-header, .rail-footer { display:none; }
  .rail-nav { flex-direction: row; }
  .nav-item { flex:1; justify-content:center; padding: 4px; gap: 4px; }
  .main-canvas { min-height:0; width:100%; }
}
@media(max-width: 440px) {
  .nav-item { flex-direction:column; font-size:11px; height:48px; white-space:nowrap; }
}
</style>
