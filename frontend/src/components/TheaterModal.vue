<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { X } from 'lucide-vue-next'
import DualVideoStudio from '@/components/DualVideoStudio.vue'
import type { ComparisonResult, MatchedSegment, StudioTimes } from '@/types/api'
import { matchTypeClass, matchTypeLabel, reviewStatusClass, reviewStatusLabel } from '@/utils/format'

const props = defineProps<{
  result: ComparisonResult
  segments: MatchedSegment[]
  startAt: StudioTimes | null
}>()

const emit = defineEmits<{
  close: [times: StudioTimes | null]
}>()

const studio = ref<InstanceType<typeof DualVideoStudio> | null>(null)

function close() {
  emit('close', studio.value?.getTimes() ?? props.startAt)
}

function onKey(e: KeyboardEvent) {
  if (e.key === 'Escape') {
    e.preventDefault()
    e.stopPropagation()
    close()
  }
}

onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <Teleport to="body">
    <Transition name="theater" appear>
      <div class="theater-backdrop" @mousedown.self="close">
        <div class="theater" role="dialog" aria-modal="true" aria-label="劇院模式並排檢視">
          <header class="th-head">
            <div class="th-title">
              <span class="pill" :class="matchTypeClass(result.match_type)">{{ matchTypeLabel(result.match_type) }}</span>
              <span class="th-score mono">{{ result.overall_score.toFixed(1) }}%</span>
              <span class="th-names truncate">
                {{ result.ref_title || result.ref_media_id }}
                <span class="muted">↔</span>
                {{ result.target_title || result.target_media_id }}
              </span>
            </div>
            <div class="th-right">
              <span class="th-keys">
                <span class="kbd">空白</span> 播放
                <span class="kbd">←</span><span class="kbd">→</span> 逐秒
                <span class="kbd">[</span><span class="kbd">]</span> 片段
                <span class="kbd">1</span><span class="kbd">2</span><span class="kbd">3</span> 審核
              </span>
              <span class="pill" :class="reviewStatusClass(result.review_status)">{{ reviewStatusLabel(result.review_status) }}</span>
              <button class="icon-btn" title="關閉 (Esc)" @click="close"><X :size="16" /></button>
            </div>
          </header>
          <div class="th-body">
            <DualVideoStudio ref="studio" :result="result" :segments="segments" variant="theater" :start-at="startAt" :hotkeys="true" />
          </div>
        </div>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
.theater-backdrop {
  position: fixed;
  inset: 0;
  z-index: 100;
  background: var(--bg-overlay);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 3vh 3vw;
}

.theater {
  width: min(1680px, 100%);
  max-height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--bg-surface);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-modal);
  overflow: hidden;
}

.th-head {
  height: 50px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 0 12px 0 18px;
  border-bottom: 1px solid var(--border-subtle);
}

.th-title {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.th-score {
  font-size: 15px;
  font-weight: 600;
}

.th-names {
  font-size: 13px;
  color: var(--text-secondary);
}

.th-right {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-shrink: 0;
}

.th-keys {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  color: var(--text-muted);
}

.th-keys .kbd + .kbd {
  margin-left: -1px;
}

.th-keys .kbd:not(:first-child) {
  margin-left: 6px;
}

.th-keys .kbd + .kbd:not(:first-child) {
  margin-left: 0;
}

.th-body {
  padding: 18px 20px 20px;
  overflow: auto;
}

@media (max-width: 1360px) {
  .th-keys {
    display: none;
  }
}

.theater-enter-active,
.theater-leave-active {
  transition: opacity 140ms cubic-bezier(0.2, 0, 0, 1);
}

.theater-enter-active .theater,
.theater-leave-active .theater {
  transition: transform 140ms cubic-bezier(0.2, 0, 0, 1);
}

.theater-enter-from,
.theater-leave-to {
  opacity: 0;
}

.theater-enter-from .theater,
.theater-leave-to .theater {
  transform: scale(0.985);
}
</style>
