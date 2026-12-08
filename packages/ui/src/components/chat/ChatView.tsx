import { useCallback, useMemo, useState } from "react"
import {
  Chatbot,
  ChatbotAlert,
  ChatbotContent,
  ChatbotConversationHistoryNav,
  ChatbotFooter,
  ChatbotFootnote,
  ChatbotHeader,
  ChatbotHeaderActions,
  ChatbotHeaderMain,
  ChatbotHeaderMenu,
  ChatbotHeaderNewChatButton,
  ChatbotHeaderTitle,
  ChatbotWelcomePrompt,
  ChatbotDisplayMode,
  Message,
  MessageBox,
  MessageBar,
  type Conversation,
} from "@patternfly/chatbot"
import { DropdownItem, DropdownList, Label } from "@patternfly/react-core"
import { useChat } from "../../hooks/useChat"
import { useReadiness } from "../../hooks/useReadiness"
import { useSessions } from "../../hooks/useSessions"
import { SignalTrace } from "../SignalTrace"
import { Citations } from "./Citations"
import { reindexCitationAnchors } from "./citationNumbering"

const CHATBOT_DISPLAY_MODE = ChatbotDisplayMode.embedded

const SUGGESTED_PROMPTS = [
  {
    title: "Alarm triage",
    message: "A BGP session on a peering router keeps flapping. How do I triage it?",
  },
  {
    title: "Runbook lookup",
    message: "What does the runbook say about 5G AMF registration failures?",
  },
  {
    title: "Escalation policy",
    message: "When should I escalate a transport outage to the vendor?",
  },
  {
    title: "Procedure summary",
    message: "Summarize the steps for an EPC S1-U connectivity check.",
  },
]

const FOOTNOTE_LABEL = "Answers are AI-generated from the NOC corpus — verify against the runbooks."

export function ChatView() {
  const {
    messages,
    streaming,
    error,
    lastDeps,
    activeSessionId,
    send,
    stop,
    startNewChat,
    loadSession,
  } = useChat()
  const { unavailable, isLoading: readinessLoading } = useReadiness()
  const { sessions, remove } = useSessions()
  const [isHistoryOpen, setIsHistoryOpen] = useState(false)
  const [composerText, setComposerText] = useState("")

  // Exactly one DELETE per removal: the react-query mutation issues it and
  // refreshes the session list on success. Removing the active session
  // resets the chat; a failed delete (e.g. 404 race) leaves it untouched.
  const handleDelete = useCallback(
    async (sessionId: string) => {
      await remove.mutateAsync(sessionId)
      if (activeSessionId === sessionId) startNewChat()
    },
    [remove, activeSessionId, startNewChat],
  )

  // Memoized so keystrokes in the composer and status-poll re-renders do
  // not rebuild the history-nav items (fresh JSX and closures each time).
  const conversations: Conversation[] = useMemo(
    () =>
      sessions.map((session) => ({
        id: session.id,
        text: session.preview || "New conversation",
        menuItems: (
          <DropdownList>
            <DropdownItem key="delete" onClick={() => handleDelete(session.id)}>
              Delete
            </DropdownItem>
          </DropdownList>
        ),
      })),
    [sessions, handleDelete],
  )

  // Memoized on [messages, streaming]: composer typing re-renders ChatView
  // without re-rendering the whole message list.
  const messageList = useMemo(
    () =>
      messages.map((message, index) => (
        <Message
          key={index}
          role={message.role === "user" ? "user" : "bot"}
          content={
            message.role === "assistant" && message.citations.length > 0
              ? reindexCitationAnchors(message.content, message.citations)
              : message.content
          }
          isLoading={
            streaming &&
            message.role === "assistant" &&
            index === messages.length - 1 &&
            message.content === ""
          }
          extraContent={
            message.role === "assistant" && message.citations.length > 0
              ? { afterMainContent: <Citations citations={message.citations} /> }
              : undefined
          }
        />
      )),
    [messages, streaming],
  )

  const backendLabel = readinessLoading
    ? "Backend: checking…"
    : unavailable.length === 0
      ? "Backend: ready"
      : `Backend: degraded (${unavailable.join(", ")})`

  return (
    <ChatbotConversationHistoryNav
      displayMode={CHATBOT_DISPLAY_MODE}
      isDrawerOpen={isHistoryOpen}
      onDrawerToggle={() => setIsHistoryOpen(!isHistoryOpen)}
      setIsDrawerOpen={setIsHistoryOpen}
      conversations={conversations}
      activeItemId={activeSessionId ?? undefined}
      onSelectActiveItem={(_event, sessionId) => {
        if (typeof sessionId === "string") void loadSession(sessionId)
      }}
      onNewChat={startNewChat}
      drawerContent={
        <Chatbot displayMode={CHATBOT_DISPLAY_MODE} className="chat-view">
          <ChatbotHeader>
            <ChatbotHeaderMain>
              {/* The masthead already carries the product name in embedded
                  mode; only fullscreen/docked views need the header title. */}
              <ChatbotHeaderTitle
                showOnFullScreen="NOC Knowledge Assistant"
                showOnDocked="NOC Knowledge Assistant"
              />
            </ChatbotHeaderMain>
            <ChatbotHeaderActions>
              <Label
                color={unavailable.length === 0 ? "green" : "orange"}
                isCompact
                className="chat-backend-status"
              >
                {backendLabel}
              </Label>
              <ChatbotHeaderNewChatButton
                onClick={startNewChat}
                tooltipContent="Start a new chat"
              />
              <ChatbotHeaderMenu
                onMenuToggle={() => setIsHistoryOpen(!isHistoryOpen)}
                tooltipContent="Conversation history"
              />
            </ChatbotHeaderActions>
          </ChatbotHeader>
          <ChatbotContent>
            {lastDeps && lastDeps.status === "degraded" ? (
              <ChatbotAlert
                variant="warning"
                title="Degraded mode"
              >{`Unavailable: ${(lastDeps.unavailable ?? ["unknown"]).join(", ")}. Answers may be fallback replies.`}</ChatbotAlert>
            ) : null}
            {error ? <ChatbotAlert variant="danger" title={error} className="chat-error" /> : null}
            <MessageBox
              aria-label="Message history"
              announcement={streaming ? "Assistant is responding" : undefined}
            >
              {messages.length === 0 ? (
                <div className="welcome-hero">
                  <SignalTrace />
                  <ChatbotWelcomePrompt
                    title="Ask the NOC Knowledge Assistant"
                    description="Answers are grounded in the network-operations runbook corpus, with citations."
                    prompts={SUGGESTED_PROMPTS.map((prompt) => ({
                      title: prompt.title,
                      message: prompt.message,
                      onClick: () => void send(prompt.message),
                    }))}
                  />
                </div>
              ) : (
                messageList
              )}
            </MessageBox>
          </ChatbotContent>
          <ChatbotFooter>
            <MessageBar
              onSendMessage={(message) => {
                setComposerText("")
                void send(String(message))
              }}
              onChange={(_event, value) => setComposerText(String(value))}
              // Always visible (disabled while streaming) so the composer
              // state is never ambiguous; while streaming, a Stop button
              // replaces it per the chatbot design guidelines.
              alwayShowSendButton
              isSendButtonDisabled={streaming || composerText.trim() === ""}
              hasStopButton={streaming}
              handleStopButton={stop}
              placeholder="Ask about an alarm, runbook, or procedure…"
            />
            <ChatbotFootnote label={FOOTNOTE_LABEL} />
          </ChatbotFooter>
        </Chatbot>
      }
    />
  )
}
