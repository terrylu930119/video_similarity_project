<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  Columns2,
  FolderClosed,
  History,
  Moon,
  PanelLeft,
  Settings2,
  Sun,
  Monitor,
  SquarePlus,
} from 'lucide-vue-next'
import { useTelemetry } from '@/composables/useTelemetry'
import { useTheme } from '@/composables/useTheme'
import { useWorkspace } from '@/composables/useWorkspace'
import CompareWorkspace from '@/views/CompareWorkspace.vue'
import HistoryView from '@/views/HistoryView.vue'
import MediaLibraryView from '@/views/MediaLibraryView.vue'
import SettingsView from '@/views/SettingsView.vue'

const { telemetry } = useTelemetry()
const { themeMode, setTheme } = useTheme()
const { activeTab, activeJob, isRunning, showBuilder, builderOpen, openBuilder, refMedia, targetMedias } =
  useWorkspace()
const collapsed = ref(localStorage.getItem('studio_rail') === 'compact')
const current = computed(() => (activeTab.value === 'workspace' && showBuilder.value ? 'new' : activeTab.value))
const entries = [
  { id: 'new', label: '建立比對任務', icon: SquarePlus },
  { id: 'workspace', label: '比對工作台', icon: Columns2 },
  { id: 'history', label: '任務紀錄', icon: History },
  { id: 'library', label: '媒體庫', icon: FolderClosed },
  { id: 'settings', label: '來源與設定', icon: Settings2 },
] as const
const themes = [
  { id: 'light', icon: Sun, label: '淺色' },
  { id: 'dark', icon: Moon, label: '深色' },
  { id: 'system', icon: Monitor, label: '跟隨系統' },
] as const

function navigate(id: (typeof entries)[number]['id']) {
  if (id === 'new') {
    if (!showBuilder.value && !refMedia.value && !targetMedias.value.length) openBuilder()
    else {
      builderOpen.value = true
      activeTab.value = 'workspace'
    }
  } else {
    if (id === 'workspace') builderOpen.value = false
    activeTab.value = id
  }
}
function toggleRail() {
  collapsed.value = !collapsed.value
  localStorage.setItem('studio_rail', collapsed.value ? 'compact' : 'wide')
}
</script>

<template>
  <div class="app-shell" :class="{ compact: collapsed }">
    <aside>
      <header>
        <svg class="logo" viewBox="0 0 40 40" fill="none" aria-hidden="true">
          <rect x="1" y="1" width="38" height="38" rx="12" fill="currentColor" />
          <path
            d="M11 13v14M16 11.6a.8.8 0 0 1 1.2-.7l13 8.3a1 1 0 0 1 0 1.6l-13 8.3a.8.8 0 0 1-1.2-.7Z"
            stroke="var(--accent-text)"
            stroke-width="2"
            stroke-linecap="round"
          />
          <path d="M20 17v6l4.7-3Z" fill="var(--accent-text)" />
        </svg>
        <strong>Video Similarity<br />Studio <small>4.2</small></strong>
      </header>
      <nav aria-label="主要導覽">
        <button
          v-for="entry in entries"
          :key="entry.id"
          :aria-current="current === entry.id ? 'page' : undefined"
          :disabled="entry.id === 'workspace' && !activeJob"
          :title="entry.id === 'workspace' && !activeJob ? '建立任務或開啟任務紀錄後即可使用' : entry.label"
          :aria-label="entry.label"
          @click="navigate(entry.id)"
        >
          <component :is="entry.icon" :size="19" />
          <span>{{ entry.label }}</span>
          <i v-if="entry.id === 'workspace' && isRunning" class="pulse-dot" />
        </button>
      </nav>
      <footer>
        <div class="seg-control" aria-label="介面主題" role="group">
          <button
            v-for="theme in themes"
            :key="theme.id"
            :title="theme.label"
            :aria-label="theme.label"
            :aria-pressed="theme.id === themeMode"
            :class="{ active: theme.id === themeMode }"
            @click="setTheme(theme.id)"
          >
            <component :is="theme.icon" :size="17" />
          </button>
        </div>
        <div class="rail-end">
          <span :title="telemetry?.gpu_name || undefined"
            ><i :class="{ online: telemetry }" />{{
              !telemetry ? '等待服務連線' : telemetry.gpu_available ? 'GPU 就緒' : 'CPU 模式'
            }}</span
          >
          <button class="icon-btn" :title="collapsed ? '展開側欄' : '收合側欄'" @click="toggleRail">
            <PanelLeft :size="17" />
          </button>
        </div>
      </footer>
    </aside>
    <main>
      <CompareWorkspace v-if="activeTab === 'workspace'" />
      <MediaLibraryView v-else-if="activeTab === 'library'" />
      <HistoryView v-else-if="activeTab === 'history'" />
      <SettingsView v-else />
    </main>
  </div>
</template>

<style scoped>
.app-shell {
  display: flex;
  height: 100dvh;
}
aside {
  width: var(--sidebar-width);
  background: var(--bg-sidebar);
  border-right: 1px solid var(--border-subtle);
  display: flex;
  flex-direction: column;
  padding: 0 14px;
  overflow: auto;
}
header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: clamp(24px, 4.3vh, 52px) 7px;
}
.logo {
  color: var(--accent);
  width: 38px;
  flex: none;
}
strong {
  font-size: 16px;
  line-height: 1.23;
  letter-spacing: -0.45px;
}
small {
  font-weight: 500;
  color: var(--text-muted);
  margin-left: 3px;
  font-size: 12px;
}
nav {
  display: flex;
  flex-direction: column;
  gap: 5px;
  flex: 1;
}
nav button {
  min-height: 45px;
  padding: 0 14px;
  display: flex;
  align-items: center;
  gap: 13px;
  color: var(--text-secondary);
  font-weight: 500;
  border-radius: var(--radius-md);
  transition: background var(--ease-ui);
}
nav button:last-child {
  margin-top: auto;
}
nav button:hover:enabled {
  background: var(--bg-hover);
}
nav button:disabled {
  color: var(--text-faint);
}
nav button[aria-current]:enabled {
  background: var(--accent-soft);
  color: var(--accent-ink);
  font-weight: 700;
}
.pulse-dot {
  margin-left: auto;
  color: var(--status-success);
}
footer {
  padding: 16px 6px;
  margin-top: 12px;
  display: grid;
  gap: 14px;
  border-top: 1px solid var(--border-subtle);
}
.seg-control {
  background: color-mix(in srgb, var(--text-muted) 8%, transparent);
  border: none;
  padding: 4px;
  border-radius: var(--radius-md);
}
.seg-control button {
  flex: 1;
  justify-content: center;
  border-radius: 7px;
  height: 30px;
}
.seg-control .active {
  color: var(--accent-ink);
  box-shadow: 0 1px 4px var(--border-subtle);
}
.rail-end,
.rail-end span {
  display: flex;
  align-items: center;
  gap: 9px;
  justify-content: space-between;
  font-size: var(--small);
  color: var(--text-secondary);
}
.rail-end i {
  background: var(--status-warning);
  width: 7px;
  height: 7px;
  margin-left: 8px;
  border-radius: 50%;
}
.rail-end i.online {
  background: var(--status-success);
}
main {
  flex: 1;
  min-width: 0;
  min-height: 0;
}
@media (min-width: 1081px) {
  .compact aside {
    width: 72px;
    padding-inline: 10px;
  }
  .compact :is(strong, span, .seg-control) {
    display: none;
  }
  .compact :is(nav button, .rail-end, header) {
    justify-content: center;
  }
}
@media (max-width: 1080px) {
  aside {
    width: 70px;
    padding-inline: 9px;
  }
  strong,
  span,
  footer {
    display: none;
  }
  nav button,
  header {
    justify-content: center;
  }
  nav button:last-child {
    margin-bottom: 14px;
  }
}
@media (max-width: 720px) {
  .app-shell {
    flex-direction: column-reverse;
  }
  aside {
    width: 100%;
    padding: 4px 4px max(4px, env(safe-area-inset-bottom));
    border-top: 1px solid var(--border-subtle);
    border-right: none;
  }
  header,
  .pulse-dot {
    display: none;
  }
  nav {
    flex-direction: row;
    gap: 2px;
  }
  nav span {
    display: block;
  }
  nav button,
  nav button:last-child {
    flex: 1;
    font-size: 11px;
    padding: 6px 0;
    margin: 0;
    flex-direction: column;
    gap: 4px;
    white-space: nowrap;
  }
}
@media (max-width: 376px) {
  nav button,
  nav button:last-child {
    font-size: 10px;
  }
}
</style>
