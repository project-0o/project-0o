import { ReasoningEffort } from '$lib/enums';
import { REASONING_EFFORT_LEVELS } from '$lib/constants/reasoning-effort';
import { REASONING_EFFORT_TOKENS } from '$lib/constants/reasoning-effort-tokens';
import type { ReasoningEffortLevel } from '$lib/types';
import type { DatabaseMessage } from '$lib/types/database';
import {
	modelsStore,
	checkModelSupportsThinking,
	supportsThinking,
	propsCacheVersion,
	loadedModelIds
} from '$lib/stores/models.svelte';
import { chatStore } from '$lib/stores/chat.svelte';
import { conversationsStore, activeMessages } from '$lib/stores/conversations.svelte';
import { isRouterMode } from '$lib/stores/server.svelte';

export interface UseReasoningMenuReturn {
	readonly modelSupportsThinking: boolean;
	readonly thinkingEnabled: boolean;
	readonly currentEffort: ReasoningEffort;
	/** display label of the current effort (template level names prettified) */
	readonly currentLabel: string;
	readonly levels: ReasoningEffortLevel[];
	isSelected(level: ReasoningEffortLevel): boolean;
	tokenLabel(level: ReasoningEffortLevel): string | null;
	select(level: ReasoningEffortLevel): void;
}

/**
 * Shared reactive state and helpers for the reasoning effort menu.
 *
 * Used by both the desktop dropdown (`ChatFormActionAddReasoningSubmenu`)
 * and the mobile sheet (`ChatFormActionAddSheet`) to avoid duplicating the
 * thinking-support derivation and the effort selection logic.
 */
export function useReasoningMenu(): UseReasoningMenuReturn {
	const conversationModel = $derived(
		chatStore.getConversationModel(activeMessages() as DatabaseMessage[])
	);

	// a router chat can carry reasoning from an earlier turn before the props
	// cache is primed, so a model that already produced thinking still qualifies
	const modelSupportsThinkingFromMessages = $derived.by(() => {
		const modelId = isRouterMode() ? modelsStore.selectedModelName || conversationModel : null;
		if (!modelId) return false;

		return conversationsStore.activeMessages.some(
			(m) => m.role === 'assistant' && m.model === modelId && !!m.reasoningContent
		);
	});

	const modelSupportsThinking = $derived.by(() => {
		loadedModelIds();
		propsCacheVersion();

		if (isRouterMode()) {
			const modelId = modelsStore.selectedModelName || conversationModel;
			return checkModelSupportsThinking(modelId ?? '') || modelSupportsThinkingFromMessages;
		}

		return supportsThinking() || modelSupportsThinkingFromMessages;
	});

	const thinkingEnabled = $derived(conversationsStore.getThinkingEnabled());
	const currentEffort = $derived(conversationsStore.getReasoningEffort());

	// 0o: when the chat template names its own reasoning_effort levels, offer those instead of
	// the generic token-budget levels
	const levels = $derived.by((): ReasoningEffortLevel[] => {
		loadedModelIds();
		propsCacheVersion();

		const modelId = isRouterMode() ? modelsStore.selectedModelName || conversationModel : null;
		const templateLevels = modelsStore.getReasoningEffortLevels(modelId);
		if (templateLevels.length === 0) return REASONING_EFFORT_LEVELS;

		return [
			REASONING_EFFORT_LEVELS[0],
			...templateLevels.map((name) => ({
				value: name,
				label: templateEffortLabel(name),
				templateLevel: true
			}))
		];
	});

	return {
		get modelSupportsThinking() {
			return modelSupportsThinking;
		},
		get thinkingEnabled() {
			return thinkingEnabled;
		},
		get currentEffort() {
			return currentEffort;
		},
		get currentLabel() {
			return templateEffortLabel(currentEffort);
		},
		get levels() {
			return levels;
		},
		isSelected(level: ReasoningEffortLevel): boolean {
			if (level.isOff) return !thinkingEnabled;
			return thinkingEnabled && currentEffort === level.value;
		},
		tokenLabel(level: ReasoningEffortLevel): string | null {
			if (level.isOff || level.templateLevel) return null;
			const tokens = REASONING_EFFORT_TOKENS[level.value];
			return tokens === -1 ? 'Unlimited' : `Max ${tokens.toLocaleString()} tokens`;
		},
		select(level: ReasoningEffortLevel): void {
			if (level.isOff) {
				conversationsStore.setThinkingEnabled(false);
				return;
			}
			conversationsStore.setThinkingEnabled(true);
			conversationsStore.setReasoningEffort(level.value as ReasoningEffort);
		}
	};
}

const TEMPLATE_EFFORT_LABELS: Record<string, string> = { xhigh: 'Extra high' };

function templateEffortLabel(name: string): string {
	return TEMPLATE_EFFORT_LABELS[name] ?? name.charAt(0).toUpperCase() + name.slice(1);
}
