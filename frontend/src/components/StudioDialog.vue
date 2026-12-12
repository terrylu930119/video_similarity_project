<script setup lang="ts">
import { onMounted, onBeforeUnmount, ref } from 'vue'
import { X } from 'lucide-vue-next'

defineProps<{ title: string; wide?: boolean; busy?: boolean }>()
const emit = defineEmits<{ close: [] }>()
const dialog = ref<HTMLDialogElement>()
onMounted(() => dialog.value?.showModal())
onBeforeUnmount(() => dialog.value?.close())
</script>

<template>
  <Teleport to="body">
    <dialog
      ref="dialog"
      :class="{ wide }"
      :aria-label="title"
      @cancel.prevent="!busy && emit('close')"
      @click.self="!busy && emit('close')"
    >
      <div class="dialog-content">
        <header class="section-head">
          <h2 class="truncate" :title="title">{{ title }}</h2>
          <button class="icon-btn" :disabled="busy" title="關閉 (Esc)" @click="emit('close')">
            <X :size="19" />
          </button>
        </header>
        <slot />
      </div>
    </dialog>
  </Teleport>
</template>
<style scoped>
dialog {
  color: var(--text-primary);
  background: var(--bg-surface);
  border: none;
  padding: 0;
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-modal);
  width: min(520px, 94vw);
  max-height: 90dvh;
}
dialog.wide {
  width: min(820px, 94vw);
}
dialog::backdrop {
  background: var(--bg-overlay);
  backdrop-filter: blur(4px);
}
.dialog-content {
  display: flex;
  flex-direction: column;
  max-height: 90dvh;
  padding: clamp(16px, 2.2vw, 28px);
  gap: 18px;
  overflow: auto;
}
header {
  flex-wrap: nowrap;
}
</style>
