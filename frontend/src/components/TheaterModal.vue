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

const modal = ref<HTMLDialogElement>()
onMounted(() => {
  modal.value?.showModal()
  // Keep Space available for playback until the user tabs to a control.
  modal.value?.focus()
})
onBeforeUnmount(() => modal.value?.close())
</script>

<template>
  <Teleport to="body">
    <dialog ref="modal" class="theater" aria-label="劇院模式並排檢視" @cancel.prevent="close" @click.self="close">
      <header class="th-head">
        <div class="th-title">
          <span class="pill" :class="matchTypeClass(result.match_type)">{{
            matchTypeLabel(result.match_type)
          }}</span>
          <span class="th-score mono">{{ result.overall_score.toFixed(1) }}%</span>
          <span class="th-names truncate">
            {{ result.ref_title || result.ref_media_id }}
            <span class="muted">↔</span>
            {{ result.target_title || result.target_media_id }}
          </span>
        </div>
        <div class="th-right">
          <span class="th-keys">
            <span class="kbd">空白</span> 播放 <span class="kbd">←</span><span class="kbd">→</span> 逐秒
            <span class="kbd">[</span><span class="kbd">]</span> 片段 <span class="kbd">1</span
            ><span class="kbd">2</span><span class="kbd">3</span> 審核
          </span>
          <span class="pill" :class="reviewStatusClass(result.review_status)">{{
            reviewStatusLabel(result.review_status)
          }}</span>
          <button class="icon-btn" title="關閉 (Esc)" @click="close"><X :size="16" /></button>
        </div>
      </header>
      <div class="th-body">
        <DualVideoStudio
          ref="studio"
          :result="result"
          :segments="segments"
          variant="theater"
          :start-at="startAt"
          :hotkeys="true"
        />
      </div>
    </dialog>
  </Teleport>
</template>

<style scoped>
.theater::backdrop {
  background: var(--bg-overlay);
  backdrop-filter: blur(4px);
}
.theater[open] {
  width: min(1680px, 96vw);
  max-width: 96vw;
  max-height: 96dvh;
  padding: 0;
  display: flex;
  flex-direction: column;
  color: var(--text-primary);
  border: none;
  background: var(--bg-surface);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-modal);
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

@media (max-width: 640px) {
  .th-names,
  .th-right .pill {
    display: none;
  }
  .th-body {
    padding: 12px;
  }
}
</style>
