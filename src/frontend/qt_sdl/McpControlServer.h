/*
    Copyright 2016-2026 melonDS team

    This file is part of melonDS.

    melonDS is free software: you can redistribute it and/or modify it under
    the terms of the GNU General Public License as published by the Free
    Software Foundation, either version 3 of the License, or (at your option)
    any later version.

    melonDS is distributed in the hope that it will be useful, but WITHOUT ANY
    WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
    FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with melonDS. If not, see http://www.gnu.org/licenses/.
*/

#ifndef MCPCONTROLSERVER_H
#define MCPCONTROLSERVER_H

#include <vector>

#include <QByteArray>
#include <QHash>
#include <QJsonObject>
#include <QJsonValue>
#include <QObject>
#include <QTcpServer>
#include <QTcpSocket>

#include "types.h"

class EmuInstance;
namespace melonDS { class NDS; }

class McpControlServer : public QObject
{
    Q_OBJECT

public:
    explicit McpControlServer(int port, QObject* parent = nullptr);
    ~McpControlServer() override;

    bool isListening() const { return server && server->isListening(); }
    int serverPort() const { return server ? server->serverPort() : 0; }

private slots:
    void onNewConnection();
    void onClientReadyRead();
    void onClientDisconnected();

private:
    EmuInstance* getEmuInstance() const;
    void processLine(QTcpSocket* socket, const QByteArray& line);
    void sendResponse(QTcpSocket* socket, const QJsonValue& id, const QJsonValue& result);
    void sendError(QTcpSocket* socket, const QJsonValue& id, int code, const QString& message);

    QJsonObject dispatch(const QString& method, const QJsonObject& params, int& errCode, QString& errMsg);

    QJsonObject handleGetStatus(int& errCode, QString& errMsg);
    QJsonObject handleLoadRom(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handlePause(int& errCode, QString& errMsg);
    QJsonObject handleResume(int& errCode, QString& errMsg);
    QJsonObject handleReset(int& errCode, QString& errMsg);
    QJsonObject handleSetSpeed(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleStepFrames(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleStepAction(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleReadMemory(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleReadMemoryBatch(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleWriteMemory(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleSearchMemory(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleGetRegisters(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleSaveState(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleLoadState(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleUndoStateLoad(int& errCode, QString& errMsg);
    QJsonObject handleInjectInput(const QJsonObject& params, int& errCode, QString& errMsg);
    QJsonObject handleClearInput(int& errCode, QString& errMsg);
    QJsonObject handleTakeScreenshot(const QJsonObject& params, int& errCode, QString& errMsg);

    static melonDS::u32 runDeterministicFrames(EmuInstance* inst, int count);
    static bool readMemoryRange(melonDS::NDS* nds, melonDS::u32 address, int length, const QString& domain, std::vector<melonDS::u8>& buf, QString& innerErr);

    QTcpServer* server = nullptr;
    QHash<QTcpSocket*, QByteArray> clientBuffers;
};

#endif // MCPCONTROLSERVER_H
