<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { ChevronDown, ChevronRight } from 'lucide-vue-next'
import type { ComparisonResult } from '@/types/api'
import { transcriptExcerpt } from '@/utils/transcript'
import { textRelationLabel } from '@/utils/format'

const props = defineProps<{ result: ComparisonResult; reading: boolean }>()
const available = computed(() => props.result.modalities?.text?.available ?? props.result.text_meaningful)
const hasTranscript = computed(() => !!(props.result.ref_transcript || props.result.target_transcript))
const showTranscript = ref(available.value)
const expandTranscript = ref(false)
watch(
  () => props.reading,
  (value) => {
    if (value && available.value) showTranscript.value = true
  }
)

const textMeta = computed(() => {
  const t = props.result.modalities?.text
  return {
    relation: t?.relation || null,
    semantic: t?.semantic_score,
    lexical: t?.lexical_score,
  }
})

const lines = computed(() => {
  const a = props.result.ref_transcript || ''
  const b = props.result.target_transcript || ''
  const highlight = available.value && textMeta.value.relation === 'verbatim_overlap'
  return [
    { role: 'ref', label: '參考', ...transcriptExcerpt(a, highlight ? b : '', expandTranscript.value) },
    { role: 'tgt', label: '目標', ...transcriptExcerpt(b, highlight ? a : '', expandTranscript.value) },
  ]
})
</script>
<template>
  <!-- Transcript -->
  <section v-if="result.ref_transcript || result.target_transcript || textMeta.relation" class="insp-section">
    <div class="section-head">
      <button
        class="disclosure"
        :disabled="!hasTranscript"
        :aria-expanded="showTranscript && hasTranscript"
        @click="showTranscript = !showTranscript"
      >
        <ChevronDown v-if="showTranscript" :size="14" />
        <ChevronRight v-else-if="hasTranscript" :size="14" />
        <span class="section-label">{{ available ? '文本關聯與轉錄' : '原始轉錄' }}</span>
      </button>
      <span v-if="available && textMeta.relation" class="muted">{{ textRelationLabel(textMeta.relation) }}</span>
    </div>
    <div v-if="!available" class="semantic-note">
      {{
        result.modalities?.text?.status === 'error' ? '文本分析失敗' : '沒有足夠的可靠文本'
      }}，本次分數未採用文本。{{ hasTranscript ? '展開可檢視原始內容。' : '' }}
    </div>
    <div v-if="available && textMeta.semantic != null" class="text-submeta tabular">
      <span>語意 {{ (textMeta.semantic * 100).toFixed(0) }}%</span>
      <span>詞組重合 {{ ((textMeta.lexical || 0) * 100).toFixed(0) }}%</span>
    </div>
    <div v-if="textMeta.relation === 'semantic_similar'" class="semantic-note">
      主題相近，缺少相同詞句，單憑此項不判定為重複。
    </div>
    <div v-if="showTranscript && hasTranscript" class="transcript">
      <div v-for="line in lines" :key="line.role" class="tr-block">
        <div class="tr-label"><i class="dot" :class="line.role" />{{ line.label }}</div>
        <p>
          <template v-for="(tok, i) in line.tokens" :key="i">
            <mark v-if="tok.hit" class="tr-hit">{{ tok.text }}</mark>
            <template v-else>{{ tok.text }}</template>
          </template>
        </p>
      </div>
      <button
        v-if="expandTranscript || lines.some((line) => line.truncated)"
        :aria-expanded="expandTranscript"
        class="btn btn-ghost btn-sm tr-expand"
        @click="expandTranscript = !expandTranscript"
      >
        {{ expandTranscript ? '收合全文' : '展開更多轉錄內容' }}
      </button>
    </div>
  </section>
</template>
<style scoped>
section {
  padding-top: 20px;
  border-top: 1px solid var(--border-subtle);
}
.section-head,
.text-submeta {
  font-size: var(--small);
}
.disclosure,
.tr-label,
.text-submeta {
  display: flex;
  gap: 7px;
  align-items: center;
}
.disclosure {
  font-weight: 600;
}
.semantic-note {
  line-height: 1.65;
  font-size: var(--small);
}
.disclosure .section-label {
  font-size: 15px;
}
.text-submeta,
.semantic-note {
  color: var(--text-muted);
  margin-top: 10px;
  gap: 14px;
}
.transcript {
  display: grid;
  gap: 16px;
  margin-top: 18px;
}
.tr-label {
  font-weight: 600;
  font-size: var(--small);
  margin-bottom: 6px;
}
.tr-block p {
  line-height: 1.75;
  overflow-wrap: anywhere;
  white-space: pre-line;
  color: var(--text-secondary);
}
.tr-hit {
  background: var(--accent-soft);
  color: var(--accent-ink);
}
@media (max-width: 600px) {
  section {
    padding-top: 12px;
  }
  .transcript {
    gap: 10px;
    margin-top: 12px;
  }
}
</style>
