<script lang="ts">
	// 0o: reasoning effort as its own button in the chat form (desktop); on small screens the
	// same menu lives in the + sheet
	import { ICON_CLASS_DEFAULT } from '$lib/constants/css-classes';
	import { Lightbulb, LightbulbOff, Check, Info } from '@lucide/svelte';
	import * as DropdownMenu from '$lib/components/ui/dropdown-menu';
	import * as Tooltip from '$lib/components/ui/tooltip';
	import { useReasoningMenu } from '$lib/hooks/use-reasoning-menu.svelte';

	interface Props {
		disabled?: boolean;
	}

	let { disabled = false }: Props = $props();

	let open = $state(false);

	const reasoning = useReasoningMenu();
</script>

{#if reasoning.modelSupportsThinking}
	<DropdownMenu.Root bind:open>
		<DropdownMenu.Trigger
			{disabled}
			aria-label="Reasoning effort"
			title="Reasoning effort"
			class="inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-sm bg-background px-1.5 py-1 text-xs whitespace-nowrap shadow-sm transition hover:bg-muted-foreground/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60 dark:bg-muted-foreground/15 dark:text-secondary-foreground {reasoning.thinkingEnabled
				? 'text-foreground'
				: 'text-muted-foreground'}"
		>
			{#if reasoning.thinkingEnabled}
				<Lightbulb class="h-3.5 w-3.5 shrink-0 text-amber-400" />
			{:else}
				<LightbulbOff class="h-3.5 w-3.5 shrink-0" />
			{/if}

			<span>{reasoning.thinkingEnabled ? reasoning.currentLabel : 'Off'}</span>
		</DropdownMenu.Trigger>

		<DropdownMenu.Content align="end" class="w-60 p-1.5">
			<div class="px-2 pt-1 pb-1.5 text-xs font-medium text-muted-foreground">Reasoning</div>

			{#each reasoning.levels as level (level.value)}
				{@const tokenLabel = reasoning.tokenLabel(level)}
				<button
					type="button"
					class="flex w-full cursor-pointer items-center gap-3 rounded-md px-2 py-1.75 text-left text-sm transition-colors hover:bg-accent"
					class:bg-accent={reasoning.isSelected(level)}
					onclick={() => {
						reasoning.select(level);
						open = false;
					}}
				>
					{#if reasoning.isSelected(level)}
						<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-foreground" />
					{:else}
						<div class="{ICON_CLASS_DEFAULT} shrink-0"></div>
					{/if}

					<span class="flex-1">{level.label}</span>

					{#if tokenLabel}
						<span class="text-[11px] text-muted-foreground opacity-60">
							{tokenLabel}
						</span>
					{/if}

					{#if level.hasInfo}
						<Tooltip.Root>
							<Tooltip.Trigger>
								<Info class="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
							</Tooltip.Trigger>
							<Tooltip.Content side="left">
								<p>Maximum reasoning effort with extended context usage</p>
							</Tooltip.Content>
						</Tooltip.Root>
					{/if}
				</button>
			{/each}
		</DropdownMenu.Content>
	</DropdownMenu.Root>
{/if}
