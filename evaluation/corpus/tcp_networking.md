# TCP Connection Management

## Three-way handshake

TCP opens a connection with a three-way handshake. The client sends a SYN with its initial sequence number. The server replies with a SYN-ACK that acknowledges the client's sequence number and carries its own initial sequence number. The client then sends an ACK, and the connection is established.

Three messages are needed, not two, because both sides must confirm that the other side can send and receive, and both initial sequence numbers must be acknowledged. A two-way handshake also could not reject an old, delayed SYN from a previous connection, which might cause the server to open a useless connection.

A SYN flood attack sends many SYN packets without completing the handshake, filling the server's half-open connection queue. SYN cookies defend against it by encoding the connection state in the sequence number instead of storing it.

## Four-way termination

Closing a connection usually takes four messages, because TCP is full duplex and each direction is closed independently. The side that closes first sends FIN, the peer acknowledges it with ACK, the peer later sends its own FIN when it has finished sending data, and the first side replies with a final ACK.

## TIME_WAIT

The side that actively closes the connection enters the TIME_WAIT state after sending the final ACK and waits for 2MSL (twice the maximum segment lifetime) before fully closing. This wait ensures the final ACK can be retransmitted if it was lost, and lets old duplicate segments from this connection expire so they do not confuse a new connection that uses the same address and port.

A server that actively closes many short connections can accumulate a large number of TIME_WAIT sockets. Using persistent connections, such as HTTP keep-alive or connection pooling, reduces how many connections are opened and closed.

## Reliability and flow control

TCP guarantees reliable, in-order delivery using sequence numbers, acknowledgments and retransmission on timeout. Flow control uses the receiver's advertised window so a fast sender does not overwhelm a slow receiver. Congestion control is a separate mechanism that protects the network, with algorithms such as slow start, congestion avoidance and fast retransmit.

## TCP versus UDP

UDP is connectionless and does not guarantee delivery or ordering, but it has lower overhead and latency. It is used for DNS queries, video streaming and online games, where speed matters more than retransmitting every lost packet.
